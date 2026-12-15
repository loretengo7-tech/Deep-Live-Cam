import Foundation

typealias Point2 = SIMD2<Float>

/// 2x3 affine transform: p' = [a b; c d] p + [tx; ty]  (same layout as cv2's M).
struct Affine {
    var a: Float, b: Float, tx: Float
    var c: Float, d: Float, ty: Float

    @inline(__always)
    func apply(_ x: Float, _ y: Float) -> (Float, Float) {
        (a * x + b * y + tx, c * x + d * y + ty)
    }

    var inverse: Affine {
        let det = a * d - b * c
        let ia = d / det, ib = -b / det, ic = -c / det, id = a / det
        return Affine(a: ia, b: ib, tx: -(ia * tx + ib * ty), c: ic, d: id, ty: -(ic * tx + id * ty))
    }

    /// Least-squares similarity (rotation + uniform scale + translation)
    /// mapping src onto dst. Equivalent to skimage's SimilarityTransform
    /// (Umeyama without reflection) used by insightface's estimate_norm.
    static func similarity(from src: [Point2], to dst: [Point2]) -> Affine {
        let n = Float(src.count)
        let ms = src.reduce(Point2(0, 0), +) / n
        let md = dst.reduce(Point2(0, 0), +) / n
        var p: Float = 0, q: Float = 0, v: Float = 0
        for (s0, d0) in zip(src, dst) {
            let s = s0 - ms, d = d0 - md
            p += s.x * d.x + s.y * d.y
            q += s.x * d.y - s.y * d.x
            v += s.x * s.x + s.y * s.y
        }
        let a = p / v, b = q / v
        return Affine(a: a, b: -b, tx: md.x - (a * ms.x - b * ms.y),
                      c: b, d: a, ty: md.y - (b * ms.x + a * ms.y))
    }
}

enum ArcFace {
    /// insightface arcface_dst for 112x112 crops.
    /// GPEN-BFR face template (normalised to 0...1), from _onnx_enhancer.py.
    static let gpenTemplate: [Point2] = [
        Point2(0.31556875, 0.4615741), Point2(0.68262291, 0.4615741), Point2(0.50009375, 0.6405054),
        Point2(0.34947187, 0.8246919), Point2(0.65343645, 0.8246919),
    ]

    static let template: [Point2] = [
        Point2(38.2946, 51.6963), Point2(73.5318, 51.5014), Point2(56.0252, 71.7366),
        Point2(41.5493, 92.3655), Point2(70.7299, 92.2041),
    ]

    /// estimate_norm(kps, size, mode='arcface'): template scaled by size/112, no x offset.
    static func alignment(for kps: [Point2], size: Int) -> Affine {
        let r = Float(size) / 112
        return Affine.similarity(from: kps, to: template.map { $0 * r })
    }

    /// warpAffine into a size x size planar RGB tensor, normalised as (v - mean) / std.
    static func crop(_ img: BGRAImage, _ m: Affine, size: Int, mean: Float, std: Float) -> [Float] {
        let inv = m.inverse
        let plane = size * size
        let k = 1 / std
        var out = [Float](repeating: 0, count: 3 * plane)
        img.withSampler { s in
            out.withUnsafeMutableBufferPointer { o in
                for v in 0..<size {
                    for u in 0..<size {
                        let (x, y) = inv.apply(Float(u), Float(v))
                        let (r, g, b) = s.rgb(x, y)
                        let i = v * size + u
                        o[i] = (r - mean) * k
                        o[plane + i] = (g - mean) * k
                        o[2 * plane + i] = (b - mean) * k
                    }
                }
            }
        }
        return out
    }
}
