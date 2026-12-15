import CoreML
import Foundation

public enum SwapModelError: Error {
    case modelNotFound
}

/// Loads a user-supplied, already-converted Core ML model.
/// This deliberately does not assume the upstream ONNX swapper can be converted
/// without graph/operator work or that its model license permits redistribution.
public final class CoreMLSwapModel {
    public let model: MLModel

    public init(modelURL: URL, computeUnits: MLComputeUnits = .all) throws {
        guard FileManager.default.fileExists(atPath: modelURL.path) else {
            throw SwapModelError.modelNotFound
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        self.model = try MLModel(contentsOf: modelURL, configuration: configuration)
    }

    /// Inputs must match the selected model's declared feature names, shapes,
    /// pixel format and preprocessing exactly. The upstream face alignment and
    /// normalization must be ported and parity-tested before calling this.
    public func predict(_ input: MLFeatureProvider) throws -> MLFeatureProvider {
        try model.prediction(from: input)
    }

    public var inputFeatureNames: [String] {
        model.modelDescription.inputDescriptionsByName.keys.sorted()
    }

    public var outputFeatureNames: [String] {
        model.modelDescription.outputDescriptionsByName.keys.sorted()
    }
}
