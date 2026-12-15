import Accelerate
import Foundation
import OnnxRuntimeBindings

struct DetectedFace {
    var box: CGRect
    var kps: [Point2]
    var score: Float
    var area: CGFloat { box.width * box.height }
}

/// Port of the desktop pipeline (insightface buffalo_l det_10g + w600k_r50,
/// inswapper_128, paste-back with a feathered mask). Not thread safe: call
/// it from one serial queue.
final class FaceSwapEngine {
    private let env: ORTEnv
    private let detector: OnnxModel
    private let recognizer: OnnxModel
    private let swapper: OnnxModel
    private let emap: [Float]  // 512x512, row-major

    private(set) var sourceLatent: [Float]?

    var detThreshold: Float = 0.5
    var nmsThreshold: Float = 0.4

    init() throws {
        env = try ORTEnv(loggingLevel: .warning)
        detector = try OnnxModel(env: env, resource: "det_10g")
        recognizer = try OnnxModel(env: env, resource: "w600k_r50")
        swapper = try OnnxModel(env: env, resource: "inswapper_128")
        guard let url = Bundle.main.url(forResource: "emap", withExtension: "bin", subdirectory: "Models")
            ?? Bundle.main.url(forResource: "emap", withExtension: "bin") else {
            throw EngineError.missingModel("emap.bin")
        }
        let data = try Data(contentsOf: url)
        guard data.count == 512 * 512 * 4 else { throw EngineError.missingModel("emap.bin") }
        emap = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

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
    func process(_ frame: inout BGRAImage, manyFaces: Bool) throws -> Int {
        guard let latent = sourceLatent else { return 0 }
        var faces = try detect(frame)
        if faces.isEmpty { return 0 }
        if !manyFaces { faces = [faces.max(by: { $0.area < $1.area })!] }
        for face in faces {
            let m = ArcFace.alignment(for: face.kps, size: 128)
            let blob = ArcFace.crop(frame, m, size: 128, mean: 0, std: 255)
            let out = try swapper.run([
                (swapper.inputNames[0], Tensor(data: blob, shape: [1, 3, 128, 128])),
                (swapper.inputNames[1], Tensor(data: latent, shape: [1, 512])),
            ])
            guard out[0].data.count == 3 * 128 * 128 else { throw EngineError.badOutput("inswapper_128") }
            pasteBack(&frame, fake: out[0].data, m: m)
        }
        return faces.count
    }

    /// Inverse-warps the 128x128 RGB [0,1] result into the frame, blended with
    /// a feathered square mask (like _fast_paste_back's soft alpha template).
    private func pasteBack(_ frame: inout BGRAImage, fake: [Float], m: Affine) {
        let size = 128, plane = size * size
        let inv = m.inverse
        let corners = [(0, 0), (size, 0), (size, size), (0, size)].map { inv.apply(Float($0.0), Float($0.1)) }
        let x1 = max(0, Int(floor(corners.map { $0.0 }.min()!)) - 2)
        let x2 = min(frame.width - 1, Int(ceil(corners.map { $0.0 }.max()!)) + 2)
        let y1 = max(0, Int(floor(corners.map { $0.1 }.min()!)) - 2)
        let y2 = min(frame.height - 1, Int(ceil(corners.map { $0.1 }.max()!)) + 2)
        if x1 >= x2 || y1 >= y2 { return }

        let border: Float = 6, feather: Float = 16
        let w = frame.width
        fake.withUnsafeBufferPointer { f in
            frame.pixels.withUnsafeMutableBufferPointer { px in
                @inline(__always) func s(_ c: Int, _ u: Float, _ v: Float) -> Float {
                    let uc = min(max(u, 0), Float(size - 1)), vc = min(max(v, 0), Float(size - 1))
                    let u0 = Int(uc), v0 = Int(vc)
                    let u1 = min(u0 + 1, size - 1), v1 = min(v0 + 1, size - 1)
                    let fu = uc - Float(u0), fv = vc - Float(v0)
                    let base = c * plane
                    let top = f[base + v0 * size + u0] * (1 - fu) + f[base + v0 * size + u1] * fu
                    let bot = f[base + v1 * size + u0] * (1 - fu) + f[base + v1 * size + u1] * fu
                    return top * (1 - fv) + bot * fv
                }
                for y in y1...y2 {
                    for x in x1...x2 {
                        let (u, v) = m.apply(Float(x), Float(y))
                        let edge = min(min(u, v), min(Float(size - 1) - u, Float(size - 1) - v))
                        let alpha = min(max((edge - border) / feather, 0), 1)
                        if alpha <= 0 { continue }
                        let i = (y * w + x) * 4
                        let r = min(max(s(0, u, v) * 255, 0), 255)
                        let g = min(max(s(1, u, v) * 255, 0), 255)
                        let b = min(max(s(2, u, v) * 255, 0), 255)
                        px[i] = UInt8(b * alpha + Float(px[i]) * (1 - alpha))
                        px[i + 1] = UInt8(g * alpha + Float(px[i + 1]) * (1 - alpha))
                        px[i + 2] = UInt8(r * alpha + Float(px[i + 2]) * (1 - alpha))
                    }
                }
            }
        }
    }

    // MARK: SCRFD detection (insightface scrfd.py, det_10g)

    func detect(_ img: BGRAImage) throws -> [DetectedFace] {
        let side = 640
        let imRatio = Float(img.height) / Float(img.width)
        let newW: Int, newH: Int
        if imRatio > 1 { newH = side; newW = Int(Float(side) / imRatio) } else { newW = side; newH = Int(Float(side) * imRatio) }
        let scale = Float(newH) / Float(img.height)

        // Letterbox top-left; padding is black pixels, i.e. (0 - 127.5) / 128 after normalisation.
        let plane = side * side
        var blob = [Float](repeating: -127.5 / 128, count: 3 * plane)
        blob.withUnsafeMutableBufferPointer { o in
            for y in 0..<newH {
                let sy = (Float(y) + 0.5) / scale - 0.5
                for x in 0..<newW {
                    let (r, g, b) = img.sample((Float(x) + 0.5) / scale - 0.5, sy)
                    let i = y * side + x
                    o[i] = (r - 127.5) / 128
                    o[plane + i] = (g - 127.5) / 128
                    o[2 * plane + i] = (b - 127.5) / 128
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
