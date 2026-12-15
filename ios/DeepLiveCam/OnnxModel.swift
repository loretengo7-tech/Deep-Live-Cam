import Foundation

enum EngineError: LocalizedError {
    case missingModel(String)
    case badOutput(String)
    case noFace
    case ort(String)

    var errorDescription: String? {
        switch self {
        case .missingModel(let n): return "Falta el modelo \(n) en el bundle."
        case .badOutput(let n): return "Salida inesperada del modelo \(n)."
        case .noFace: return "No se detectó ninguna cara."
        case .ort(let m): return "ONNX Runtime: \(m)"
        }
    }
}

struct Tensor {
    var data: [Float]
    var shape: [Int]
}

/// ONNX Runtime C API table (onnxruntime.xcframework from the official NuGet package).
private let ort: OrtApi = OrtGetApiBase().pointee.GetApi!(UInt32(ORT_API_VERSION))!.pointee

@inline(__always)
private func check(_ status: OpaquePointer?) throws {
    guard let status else { return }
    let msg = ort.GetErrorMessage!(status).map { String(cString: $0) } ?? "error desconocido"
    ort.ReleaseStatus!(status)
    throw EngineError.ort(msg)
}

/// Shared ORT environment; one per process.
final class OrtEnvironment {
    static let shared = try? OrtEnvironment()
    let env: OpaquePointer

    private init() throws {
        var e: OpaquePointer?
        try check(ort.CreateEnv!(ORT_LOGGING_LEVEL_WARNING, "dlc", &e))
        env = e!
    }
}

/// One ORT session. Prefers the Core ML execution provider (Neural Engine /
/// GPU) and falls back to CPU for any op Core ML cannot run.
final class OnnxModel {
    let name: String
    let inputNames: [String]
    let outputNames: [String]
    private let session: OpaquePointer
    private let memInfo: OpaquePointer

    init(resource: String) throws {
        name = resource
        guard let url = Bundle.main.url(forResource: resource, withExtension: "onnx", subdirectory: "Models")
            ?? Bundle.main.url(forResource: resource, withExtension: "onnx") else {
            throw EngineError.missingModel(resource + ".onnx")
        }
        guard let env = OrtEnvironment.shared?.env else { throw EngineError.ort("no se pudo crear el entorno") }

        var opts: OpaquePointer?
        try check(ort.CreateSessionOptions!(&opts))
        defer { ort.ReleaseSessionOptions!(opts) }
        try check(ort.SetSessionGraphOptimizationLevel!(opts, ORT_ENABLE_ALL))
        try check(ort.SetIntraOpNumThreads!(opts, 2))
        // If Core ML is unavailable the session simply runs on CPU.
        _ = try? check(OrtSessionOptionsAppendExecutionProvider_CoreML(opts, UInt32(COREML_FLAG_CREATE_MLPROGRAM.rawValue)))

        var s: OpaquePointer?
        try check(ort.CreateSession!(env, url.path, opts, &s))
        session = s!

        var mi: OpaquePointer?
        try check(ort.CreateCpuMemoryInfo!(OrtArenaAllocator, OrtMemTypeDefault, &mi))
        memInfo = mi!

        var alloc: UnsafeMutablePointer<OrtAllocator>?
        try check(ort.GetAllocatorWithDefaultOptions!(&alloc))
        func names(_ count: (OpaquePointer?, UnsafeMutablePointer<Int>?) -> OpaquePointer?,
                   _ get: (OpaquePointer?, Int, UnsafeMutablePointer<OrtAllocator>?, UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?) -> OpaquePointer?) throws -> [String] {
            var n = 0
            try check(count(s, &n))
            return try (0..<n).map { i in
                var p: UnsafeMutablePointer<CChar>?
                try check(get(s, i, alloc, &p))
                defer { _ = ort.AllocatorFree!(alloc, p) }
                return String(cString: p!)
            }
        }
        inputNames = try names(ort.SessionGetInputCount!, ort.SessionGetInputName!)
        outputNames = try names(ort.SessionGetOutputCount!, ort.SessionGetOutputName!)
    }

    deinit {
        ort.ReleaseSession!(session)
        ort.ReleaseMemoryInfo!(memInfo)
    }

    func run(_ inputs: [(String, Tensor)]) throws -> [Tensor] {
        // Copies of the input data must outlive Run.
        var buffers: [UnsafeMutablePointer<Float>] = []
        var values: [OpaquePointer?] = []
        defer {
            values.forEach { ort.ReleaseValue!($0) }
            buffers.forEach { $0.deallocate() }
        }
        for (_, t) in inputs {
            let buf = UnsafeMutablePointer<Float>.allocate(capacity: t.data.count)
            t.data.withUnsafeBufferPointer { buf.initialize(from: $0.baseAddress!, count: t.data.count) }
            buffers.append(buf)
            let shape = t.shape.map { Int64($0) }
            var v: OpaquePointer?
            try check(ort.CreateTensorWithDataAsOrtValue!(
                memInfo, buf, t.data.count * MemoryLayout<Float>.size, shape, shape.count,
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &v))
            values.append(v)
        }

        let inNames = inputs.map { strdup($0.0) }
        let outNames = outputNames.map { strdup($0) }
        defer { (inNames + outNames).forEach { free($0) } }
        let inPtrs: [UnsafePointer<CChar>?] = inNames.map { $0.map { UnsafePointer($0) } }
        let outPtrs: [UnsafePointer<CChar>?] = outNames.map { $0.map { UnsafePointer($0) } }

        var outputs = [OpaquePointer?](repeating: nil, count: outputNames.count)
        defer { outputs.forEach { ort.ReleaseValue!($0) } }
        try check(ort.Run!(session, nil, inPtrs, values, values.count, outPtrs, outPtrs.count, &outputs))

        return try outputs.map { v in
            var info: OpaquePointer?
            try check(ort.GetTensorTypeAndShape!(v, &info))
            defer { ort.ReleaseTensorTypeAndShapeInfo!(info) }
            var dimsCount = 0
            try check(ort.GetDimensionsCount!(info, &dimsCount))
            var dims = [Int64](repeating: 0, count: dimsCount)
            try check(ort.GetDimensions!(info, &dims, dimsCount))
            var count = 0
            try check(ort.GetTensorShapeElementCount!(info, &count))
            var raw: UnsafeMutableRawPointer?
            try check(ort.GetTensorMutableData!(v, &raw))
            guard let raw else { throw EngineError.badOutput(name) }
            let data = Array(UnsafeBufferPointer(start: raw.assumingMemoryBound(to: Float.self), count: count))
            return Tensor(data: data, shape: dims.map { Int($0) })
        }
    }
}
