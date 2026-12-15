import CoreGraphics
import CoreVideo
import UIKit

/// 8-bit BGRA image, tightly packed (width * 4 bytes per row).
/// Same channel order as OpenCV's BGR frames in the desktop app, plus alpha.
struct BGRAImage {
    let width: Int
    let height: Int
    var pixels: [UInt8]

    init(width: Int, height: Int, pixels: [UInt8]) {
        self.width = width
        self.height = height
        self.pixels = pixels
    }

    init(pixelBuffer pb: CVPixelBuffer) {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let rowBytes = CVPixelBufferGetBytesPerRow(pb)
        let base = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
        var out = [UInt8](repeating: 0, count: w * h * 4)
        let w4 = w * 4
        out.withUnsafeMutableBufferPointer { dst in
            for y in 0..<h {
                memcpy(dst.baseAddress! + y * w4, base + y * rowBytes, w4)
            }
        }
        width = w
        height = h
        pixels = out
    }

    /// Draws a UIImage (honouring its orientation) into BGRA, scaled so the
    /// longest side is at most maxSide.
    init?(uiImage ui: UIImage, maxSide: CGFloat = 1280) {
        let s = min(1, maxSide / max(ui.size.width, ui.size.height))
        let w = max(1, Int(ui.size.width * s)), h = max(1, Int(ui.size.height * s))
        var px = [UInt8](repeating: 0, count: w * h * 4)
        let ok = px.withUnsafeMutableBytes { buf -> Bool in
            guard let ctx = CGContext(
                data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
            ) else { return false }
            ctx.translateBy(x: 0, y: CGFloat(h))
            ctx.scaleBy(x: 1, y: -1)
            UIGraphicsPushContext(ctx)
            ui.draw(in: CGRect(x: 0, y: 0, width: w, height: h))
            UIGraphicsPopContext()
            return true
        }
        guard ok else { return nil }
        self.init(width: w, height: h, pixels: px)
    }

    func cgImage() -> CGImage? {
        let data = Data(pixels) as CFData
        guard let provider = CGDataProvider(data: data) else { return nil }
        return CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue),
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )
    }

    func uiImage() -> UIImage? { cgImage().map { UIImage(cgImage: $0) } }

    /// Bilinear sample with border replicate. Returns (r, g, b) in 0...255.
    @inline(__always)
    func sample(_ x: Float, _ y: Float) -> (Float, Float, Float) {
        let xc = min(max(x, 0), Float(width - 1))
        let yc = min(max(y, 0), Float(height - 1))
        let x0 = Int(xc), y0 = Int(yc)
        let x1 = min(x0 + 1, width - 1), y1 = min(y0 + 1, height - 1)
        let fx = xc - Float(x0), fy = yc - Float(y0)
        return pixels.withUnsafeBufferPointer { p in
            let i00 = (y0 * width + x0) * 4, i01 = (y0 * width + x1) * 4
            let i10 = (y1 * width + x0) * 4, i11 = (y1 * width + x1) * 4
            @inline(__always) func ch(_ c: Int) -> Float {
                let top = Float(p[i00 + c]) * (1 - fx) + Float(p[i01 + c]) * fx
                let bot = Float(p[i10 + c]) * (1 - fx) + Float(p[i11 + c]) * fx
                return top * (1 - fy) + bot * fy
            }
            return (ch(2), ch(1), ch(0))
        }
    }
}
