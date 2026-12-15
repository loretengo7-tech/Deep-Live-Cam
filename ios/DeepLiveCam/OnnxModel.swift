import Foundation
import OnnxRuntimeBindings

enum EngineError: LocalizedError {
    case missingModel(String)
    case badOutput(String)
    case noFace

    var errorDescription: String? {
        switch self {
        case .missingModel(let n): return "Falta el modelo \(n) en el bundle."
        case .badOutput(let n): return "Salida inesperada del modelo \(n)."
        case .noFace: return "No se detectó ninguna cara."
        }
    }
}

struct Tensor {
    var data: [Float]
    var shape: [Int]
}

/// Thin wrapper around an ORT session that prefers the Core ML execution
/// provider (Neural Engine / GPU) and falls back to CPU for unsupported ops.
final class OnnxModel {
    let name: String
    let session: ORTSession
    let inputNames: [String]
    let outputNames: [String]

    init(env: ORTEnv, resource: String) throws {
        name = resource
        guard let url = Bundle.main.url(forResource: resource, withExtension: "onnx", subdirectory: "Models")
            ?? Bundle.main.url(forResource: resource, withExtension: "onnx") else {
            throw EngineError.missingModel(resource + ".onnx")
        }
        let opts = try ORTSessionOptions()
        try opts.setGraphOptimizationLevel(.all)
        try opts.setIntraOpNumThreads(2)
        let coreml = ORTCoreMLExecutionProviderOptions()
        try? opts.appendCoreMLExecutionProvider(with: coreml)
        session = try ORTSession(env: env, modelPath: url.path, sessionOptions: opts)
        inputNames = try session.inputNames()
        outputNames = try session.outputNames()
    }

    func run(_ inputs: [(String, Tensor)]) throws -> [Tensor] {
        var feeds: [String: ORTValue] = [:]
        for (key, t) in inputs {
            let bytes = t.data.withUnsafeBufferPointer { NSMutableData(bytes: $0.baseAddress, length: $0.count * 4) }
            feeds[key] = try ORTValue(tensorData: bytes, elementType: .float, shape: t.shape.map { NSNumber(value: $0) })
        }
        let out = try session.run(withInputs: feeds, outputNames: Set(outputNames), runOptions: nil)
        return try outputNames.map { key in
            guard let v = out[key] else { throw EngineError.badOutput(name) }
            let shape = try v.tensorTypeAndShapeInfo().shape.map { $0.intValue }
            let raw = try v.tensorData()
            var arr = [Float](repeating: 0, count: raw.length / 4)
            arr.withUnsafeMutableBytes { _ = memcpy($0.baseAddress!, raw.bytes, raw.length) }
            return Tensor(data: arr, shape: shape)
        }
    }
}
