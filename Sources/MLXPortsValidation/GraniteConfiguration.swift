// GraniteConfiguration.swift
// Extracted from dataset.jsonl entry 14: Granite.swift MLX-Swift port
// (Port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/granite.py)
//
// Production bug fixed: mlpBias used container.decode(_:forKey:) with a dead ?? false
// fallback. container.decode throws DecodingError.keyNotFound when the key is absent,
// so the ?? false never executed and any Granite config.json omitting mlp_bias crashed
// at model-load time. Fixed to container.decodeIfPresent(_:forKey:) ?? false.

import Foundation

public struct GraniteConfiguration: Codable, Sendable {
    public var hiddenSize: Int
    public var hiddenLayers: Int
    public var intermediateSize: Int
    public var attentionHeads: Int
    public var rmsNormEps: Float
    public var vocabularySize: Int
    public var logitsScaling: Float
    public var attentionMultiplier: Float
    public var embeddingMultiplier: Float
    public var residualMultiplier: Float
    public var maxPositionEmbeddings: Int
    public var kvHeads: Int
    public var attentionBias: Bool
    public var mlpBias: Bool
    public var ropeTheta: Float
    public var ropeTraditional: Bool = false
    public var tieWordEmbeddings: Bool = true

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case logitsScaling = "logits_scaling"
        case attentionMultiplier = "attention_multiplier"
        case embeddingMultiplier = "embedding_multiplier"
        case residualMultiplier = "residual_multiplier"
        case maxPositionEmbeddings = "max_position_embeddings"
        case kvHeads = "num_key_value_heads"
        case attentionBias = "attention_bias"
        case mlpBias = "mlp_bias"
        case ropeTheta = "rope_theta"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        self.hiddenLayers = try container.decode(Int.self, forKey: .hiddenLayers)
        self.intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
        self.attentionHeads = try container.decode(Int.self, forKey: .attentionHeads)
        self.rmsNormEps = try container.decode(Float.self, forKey: .rmsNormEps)
        self.vocabularySize = try container.decode(Int.self, forKey: .vocabularySize)
        self.logitsScaling = try container.decode(Float.self, forKey: .logitsScaling)
        self.attentionMultiplier = try container.decode(Float.self, forKey: .attentionMultiplier)
        self.embeddingMultiplier = try container.decode(Float.self, forKey: .embeddingMultiplier)
        self.residualMultiplier = try container.decode(Float.self, forKey: .residualMultiplier)
        self.maxPositionEmbeddings = try container.decode(Int.self, forKey: .maxPositionEmbeddings)
        self.kvHeads = try container.decode(Int.self, forKey: .kvHeads)
        self.attentionBias = try container.decode(Bool.self, forKey: .attentionBias)
        // FIX: was container.decode(Bool.self, forKey: .mlpBias) ?? false
        // container.decode throws DecodingError.keyNotFound when key absent; ?? false is dead code.
        // Granite config.json may omit mlp_bias (defaults to false in Python reference).
        // Must use decodeIfPresent so missing key yields nil, then ?? false gives the default.
        self.mlpBias = try container.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? false
        self.ropeTheta = try container.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000_000.0
        self.tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
    }
}
