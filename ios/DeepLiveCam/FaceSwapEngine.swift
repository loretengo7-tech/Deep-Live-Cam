import Accelerate
import Foundation

struct DetectedFace {
    var box: CGRect
    var kps: [Point2]
    var score: Float
    var area: CGFloat { box.width * box.height }
}

/// Port of the desktop pipeline: insightface buffalo_l det_10g + w600k_r50,
/// inswapper_128, paste-back with the desktop's elliptical soft mask, and an
/// optional GPEN-BFR-256 enhancer. Not thread safe: call it from one serial queue.
final class FaceSwapEngine {
    private let detector: OnnxModel
    private let recognizer: OnnxModel
    private let swapper: OnnxModel
    private let enhancer: OnnxModel?
    private let emap: [Float]  // 512x512, row-major
    private let swapAlpha: [Float] = FaceSwapEngine.ellipticalAlpha(size: 128)
    private let enhanceAlpha: [Float] = FaceSwapEngine.borderAlpha(size: 256)

    /// det_10g is exported with a fixed 320x320 input (see scripts/fetch_models.py).
    static let detSize = 320

    private(set) var sourceLatent: [Float]?
    /// Milliseconds spent in each stage of the last process() call.
    private(set) var lastTimings = ""

    var detThreshold: Float = 0.5
    var nmsThreshold: Float = 0.4

    init() throws {
        // Same compute-unit split as the desktop app on Apple Silicon: detection
        // on the GPU so it can overlap with the swap model on the Neural Engine.
        detector = try OnnxModel(resource: "det_10g", computeUnits: "CPUAndGPU")
        recognizer = try OnnxModel(resource: "w600k_r50", computeUnits: "ALL")
        swapper = try OnnxModel(resource: "inswapper_128", computeUnits: "ALL")
        enhancer = try? OnnxModel(resource: "GPEN-BFR-256", computeUnits: "ALL")
        guard let url = Bundle.main.url(forResource: "emap", withExtension: "bin", subdirectory: "Models")
            ?? Bundle.main.url(forResource: "emap", withExtension: "bin") else {
            throw EngineError.missingModel("emap.bin")
        }
        let data = try Data(contentsOf: url)
        guard data.count == 512 * 512 * 4 else { throw EngineError.missingModel("emap.bin") }
        emap = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    var hasEnhancer: Bool { enhancer != nil }

    // MARK: Source face

    /// Picks the largest face in the image and stores its swap latent.
    @discardableResult
    func setSource(_ img: BGRAImage) throws -> DetectedFace {
        guard let face = try detect(img).max(by: { $0.area < $1.area }) else { throw EngineError.noFace }
        let emb = try embedding(img, face)
        // latent = normed_embedding @ emap, then L2-normalise (INSwapper.get).
        var latent = [Float](repeating: 0, count: 512)
        vDSP_mmul(emb, 1, emap, 1, &latent, 1, 1, 512, 512)
        sourceLatent = normalized(latent)
        return face
    }

    private func embedding(_ img: BGRAImage, _ face: DetectedFace) throws -> [Float] {
        let m = ArcFace.alignment(for: face.kps, size: 112)
        let blob = ArcFace.crop(img, m, size: 112, mean: 127.5, std: 127.5)
        let out = try recognizer.run([(recognizer.inputNames[0], Tensor(data: blob, shape: [1, 3, 112, 112]))])
        return normalized(out[0].data)
    }

    private func normalized(_ v: [Float]) -> [Float] {
        var n: Float = 0
        vDSP_svesq(v, 1, &n, vDSP_Length(v.count))
        let s = 1 / max(n.squareRoot(), 1e-12)
        return v.map { $0 * s }
    }

    // MARK: Frame processing

    /// Swaps the source face onto the largest face (or every face) in place.
    /// Returns the number of faces swapped.
    @discardableResult
    func process(_ frame: inout BGRAImage, manyFaces: Bool, enhance: Bool) throws -> Int {
        guard let latent = sourceLatent else { return 0 }
        func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }
        var t = now()
        var tDet = 0.0, tSwap = 0.0, tEnh = 0.0
        defer {
            lastTimings = String(format: "det %.0f · swap %.0f", tDet, tSwap) + (enhance ? String(format: " · gpen %.0f", tEnh) : "") + " ms"
        }
        var faces = try detect(frame)
        tDet = now() - t
        if faces.isEmpty { return 0 }
        if !manyFaces { faces = [faces.max(by: { $0.area < $1.area })!] }
        for face in faces {
            t = now()
            let m = ArcFace.alignment(for: face.kps, size: 128)
            let blob = ArcFace.crop(frame, m, size: 128, mean: 0, std: 255)
            let out = try swapper.run([
                (swapper.inputNames[0], Tensor(data: blob, shape: [1, 3, 128, 128])),
                (swapper.inputNames[1], Tensor(data: latent, shape: [1, 512])),
            ])
            guard out[0].data.count == 3 * 128 * 128 else { throw EngineError.badOutput("inswapper_128") }
            paste(&frame, face: out[0].data, size: 128, m: m, alpha: swapAlpha, scale: 255, offset: 0)
            tSwap += now() - t
            t = now()
            if enhance, let enhancer {
                // GPEN-BFR-256 on the swapped face (face_enhancer_gpen256.py).
                let g = Affine.similarity(from: face.kps, to: ArcFace.gpenTemplate.map { $0 * 256 })
                let gblob = ArcFace.crop(frame, g, size: 256, mean: 127.5, std: 127.5)
                let gout = try enhancer.run([(enhancer.inputNames[0], Tensor(data: gblob, shape: [1, 3, 256, 256]))])
                guard gout[0].data.count == 3 * 256 * 256 else { throw EngineError.badOutput("GPEN-BFR-256") }
                // Output is RGB in [-1, 1].
                paste(&frame, face: gout[0].data, size: 256, m: g, alpha: enhanceAlpha, scale: 127.5, offset: 127.5)
                tEnh += now() - t
            }
        }
        return faces.count
    }

    /// Inverse-warps a size x size planar RGB result into the frame, blended with
    /// an alpha template in aligned space (like _fast_paste_back). Pixel values
    /// are v * scale + offset.
    private func paste(_ frame: inout BGRAImage, face: [Float], size: Int, m: Affine, alpha: [Float],
                       scale: Float, offset: Float) {
        let plane = size * size
        let inv = m.inverse
        let n = Float(size)
        let corners = [(0, 0), (size, 0), (size, size), (0, size)].map { inv.apply(Float($0.0), Float($0.1)) }
        let x1 = max(0, Int(floor(corners.map { $0.0 }.min()!)) - 2)
        let x2 = min(frame.width - 1, Int(ceil(corners.map { $0.0 }.max()!)) + 2)
        let y1 = max(0, Int(floor(corners.map { $0.1 }.min()!)) - 2)
        let y2 = min(frame.height - 1, Int(ceil(corners.map { $0.1 }.max()!)) + 2)
        if x1 >= x2 || y1 >= y2 { return }

        let w = frame.width
        face.withUnsafeBufferPointer { f in
            alpha.withUnsafeBufferPointer { a in
                frame.pixels.withUnsafeMutableBufferPointer { px in
                    for y in y1...y2 {
                        for x in x1...x2 {
                            let (u, v) = m.apply(Float(x), Float(y))
                            // Outside the aligned square the template is 0 (borderValue=0).
                            if u < -1 || v < -1 || u > n || v > n { continue }
                            let uc = min(max(u, 0), n - 1), vc = min(max(v, 0), n - 1)
                            let u0 = Int(uc), v0 = Int(vc)
                            let u1 = min(u0 + 1, size - 1), v1 = min(v0 + 1, size - 1)
                            let fu = uc - Float(u0), fv = vc - Float(v0)
                            let w00 = (1 - fu) * (1 - fv), w01 = fu * (1 - fv), w10 = (1 - fu) * fv, w11 = fu * fv
                            let j00 = v0 * size + u0, j01 = v0 * size + u1, j10 = v1 * size + u0, j11 = v1 * size + u1
                            let al = a[j00] * w00 + a[j01] * w01 + a[j10] * w10 + a[j11] * w11
                            if al <= 0.002 { continue }
                            @inline(__always) func ch(_ c: Int) -> Float {
                                let b = c * plane
                                let val = (f[b + j00] * w00 + f[b + j01] * w01 + f[b + j10] * w10 + f[b + j11] * w11) * scale + offset
                                return min(max(val, 0), 255)
                            }
                            let i = (y * w + x) * 4
                            let ia = 1 - al
                            px[i] = UInt8(ch(2) * al + Float(px[i]) * ia)
                            px[i + 1] = UInt8(ch(1) * al + Float(px[i + 1]) * ia)
                            px[i + 2] = UInt8(ch(0) * al + Float(px[i + 2]) * ia)
                        }
                    }
                }
            }
        }
    }

    /// _get_soft_alpha: filled ellipse (axes 0.44 * size) + GaussianBlur(31x31, sigma 12).
    static func ellipticalAlpha(size: Int) -> [Float] {
        let c = Float(size / 2), r = Float(Int(Float(size) * 0.44))
        var mask = [Float](repeating: 0, count: size * size)
        for y in 0..<size {
            for x in 0..<size {
                let dx = (Float(x) - c) / r, dy = (Float(y) - c) / r
                if dx * dx + dy * dy <= 1 { mask[y * size + x] = 1 }
            }
        }
        let k = 15, sigma: Float = 12
        var kernel = (-k...k).map { exp(-Float($0 * $0) / (2 * sigma * sigma)) }
        let sum = kernel.reduce(0, +)
        kernel = kernel.map { $0 / sum }
        // Separable blur with reflect-101 borders (cv2 default).
        func reflect(_ i: Int) -> Int {
            var i = i
            while i < 0 || i >= size { i = i < 0 ? -i : 2 * size - 2 - i }
            return i
        }
        var tmp = [Float](repeating: 0, count: size * size)
        for y in 0..<size {
            for x in 0..<size {
                var acc: Float = 0
                for t in -k...k { acc += mask[y * size + reflect(x + t)] * kernel[t + k] }
                tmp[y * size + x] = acc
            }
        }
        var out = [Float](repeating: 0, count: size * size)
        for y in 0..<size {
            for x in 0..<size {
                var acc: Float = 0
                for t in -k...k { acc += tmp[reflect(y + t) * size + x] * kernel[t + k] }
                out[y * size + x] = acc
            }
        }
        return out
    }

    /// Enhancer blend mask: 1 inside, linear ramp over size/16 at the borders.
    static func borderAlpha(size: Int) -> [Float] {
        let border = max(1, size / 16)
        func ramp(_ i: Int) -> Float {
            if i < border { return Float(i) / Float(border - 1) }
            if i >= size - border { return Float(size - 1 - i) / Float(border - 1) }
            return 1
        }
        var out = [Float](repeating: 0, count: size * size)
        for y in 0..<size { for x in 0..<size { out[y * size + x] = min(ramp(x), ramp(y)) } }
        return out
    }

    // MARK: SCRFD detection (insightface scrfd.py, det_10g)

    func detect(_ img: BGRAImage) throws -> [DetectedFace] {
        let side = FaceSwapEngine.detSize
        let imRatio = Float(img.height) / Float(img.width)
        let newW: Int, newH: Int
        if imRatio > 1 { newH = side; newW = Int(Float(side) / imRatio) } else { newW = side; newH = Int(Float(side) * imRatio) }
        let scale = Float(newH) / Float(img.height)

        // Letterbox top-left; padding is black pixels, i.e. (0 - 127.5) / 128 after normalisation.
        // Downscaling by more than 2x samples a 2x2 box per tap to limit aliasing.
        let plane = side * side
        var blob = [Float](repeating: -127.5 / 128, count: 3 * plane)
        let inv = 1 / scale
        let quarter = inv > 2 ? inv * 0.25 : 0
        img.withSampler { s in
            blob.withUnsafeMutableBufferPointer { o in
                for y in 0..<newH {
                    let sy = (Float(y) + 0.5) * inv - 0.5
                    for x in 0..<newW {
                        let sx = (Float(x) + 0.5) * inv - 0.5
                        var (r, g, b) = s.rgb(sx, sy)
                        if quarter > 0 {
                            let a = s.rgb(sx - quarter, sy - quarter), c = s.rgb(sx + quarter, sy - quarter)
                            let d = s.rgb(sx - quarter, sy + quarter), e = s.rgb(sx + quarter, sy + quarter)
                            r = (a.0 + c.0 + d.0 + e.0) * 0.25
                            g = (a.1 + c.1 + d.1 + e.1) * 0.25
                            b = (a.2 + c.2 + d.2 + e.2) * 0.25
                        }
                        let i = y * side + x
                        o[i] = (r - 127.5) / 128
                        o[plane + i] = (g - 127.5) / 128
                        o[2 * plane + i] = (b - 127.5) / 128
                    }
                }
            }
        }
        let outs = try detector.run([(detector.inputNames[0], Tensor(data: blob, shape: [1, 3, side, side]))])

        var candidates: [DetectedFace] = []
        for stride in [8, 16, 32] {
            let fw = side / stride
            let count = fw * fw * 2  // 2 anchors per location
            func find(_ lastDim: Int) throws -> [Float] {
                guard let t = outs.first(where: { $0.shape.last == lastDim && $0.data.count == count * lastDim }) else {
                    throw EngineError.badOutput("det_10g")
                }
                return t.data
            }
            let scores = try find(1), boxes = try find(4), kps = try find(10)
            let st = Float(stride)
            for i in 0..<count where scores[i] >= detThreshold {
                let loc = i / 2
                let cx = Float(loc % fw) * st, cy = Float(loc / fw) * st
                let bx1 = (cx - boxes[i * 4] * st) / scale
                let by1 = (cy - boxes[i * 4 + 1] * st) / scale
                let bx2 = (cx + boxes[i * 4 + 2] * st) / scale
                let by2 = (cy + boxes[i * 4 + 3] * st) / scale
                var pts: [Point2] = []
                for k in 0..<5 {
                    pts.append(Point2((cx + kps[i * 10 + 2 * k] * st) / scale, (cy + kps[i * 10 + 2 * k + 1] * st) / scale))
                }
                candidates.append(DetectedFace(
                    box: CGRect(x: CGFloat(bx1), y: CGFloat(by1), width: CGFloat(bx2 - bx1), height: CGFloat(by2 - by1)),
                    kps: pts, score: scores[i]))
            }
        }
        return nms(candidates)
    }

    private func nms(_ faces: [DetectedFace]) -> [DetectedFace] {
        var keep: [DetectedFace] = []
        for f in faces.sorted(by: { $0.score > $1.score }) {
            let overlaps = keep.contains { k in
                let inter = k.box.intersection(f.box)
                if inter.isNull { return false }
                let ia = inter.width * inter.height
                return Float(ia / (k.area + f.area - ia)) > nmsThreshold
            }
            if !overlaps { keep.append(f) }
        }
        return keep
    }
}
