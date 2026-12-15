import CoreMedia
import CoreVideo
import Foundation

/// Bounded live-frame scheduler: at most one inference task runs at a time.
/// New camera frames replace the pending frame instead of creating a latency backlog.
public final class LatestFrameScheduler {
    public typealias Handler = (CVPixelBuffer, CMTime) -> Void

    private let lock = NSLock()
    private let queue = DispatchQueue(label: "deep-live-cam.inference", qos: .userInitiated)
    private var isProcessing = false
    private var pending: (CVPixelBuffer, CMTime)?
    private let handler: Handler

    public init(handler: @escaping Handler) {
        self.handler = handler
    }

    public func submit(_ pixelBuffer: CVPixelBuffer, timestamp: CMTime) {
        lock.lock()
        pending = (pixelBuffer, timestamp)
        guard !isProcessing else {
            lock.unlock()
            return
        }
        isProcessing = true
        lock.unlock()
        queue.async { self.drainLatest() }
    }

    private func drainLatest() {
        while true {
            lock.lock()
            let frame = pending
            pending = nil
            if frame == nil {
                isProcessing = false
                lock.unlock()
                return
            }
            lock.unlock()

            if let frame {
                autoreleasepool {
                    handler(frame.0, frame.1)
                }
            }
        }
    }
}
