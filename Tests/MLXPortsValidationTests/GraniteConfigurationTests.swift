// GraniteConfigurationTests.swift
// Tests for the GraniteConfiguration bug fix (dataset.jsonl entry 14).
//
// Bug: mlpBias used container.decode(_:forKey:) ?? false.
// container.decode throws DecodingError.keyNotFound when the key is absent, so ?? false
// never executed. Any Granite config.json omitting "mlp_bias" crashed at model load.
// Fix: container.decodeIfPresent(_:forKey:) ?? false.

import Foundation
import Testing
@testable import MLXPortsValidation

// Minimal required fields for a valid Granite config, mirroring real Granite model configs
private let fullConfigJSON = """
{
    "hidden_size": 2048,
    "num_hidden_layers": 32,
    "intermediate_size": 8192,
    "num_attention_heads": 32,
    "rms_norm_eps": 1e-05,
    "vocab_size": 49152,
    "logits_scaling": 8.0,
    "attention_multiplier": 0.0884,
    "embedding_multiplier": 12.0,
    "residual_multiplier": 0.22,
    "max_position_embeddings": 4096,
    "num_key_value_heads": 8,
    "attention_bias": false,
    "mlp_bias": true
}
"""

// Config that omits mlp_bias entirely — this is valid per the Python reference default (False)
// and was the crash case before the fix.
private let configWithoutMlpBiasJSON = """
{
    "hidden_size": 2048,
    "num_hidden_layers": 32,
    "intermediate_size": 8192,
    "num_attention_heads": 32,
    "rms_norm_eps": 1e-05,
    "vocab_size": 49152,
    "logits_scaling": 8.0,
    "attention_multiplier": 0.0884,
    "embedding_multiplier": 12.0,
    "residual_multiplier": 0.22,
    "max_position_embeddings": 4096,
    "num_key_value_heads": 8,
    "attention_bias": false
}
"""

@Suite("GraniteConfiguration JSON decoding")
struct GraniteConfigurationTests {

    @Test("decodes mlp_bias: true when key is present and true")
    func decodesMlpBiasTrue() throws {
        let data = Data(fullConfigJSON.utf8)
        let config = try JSONDecoder().decode(GraniteConfiguration.self, from: data)
        #expect(config.mlpBias == true)
    }

    @Test("decodes mlp_bias as false default when key is absent (was crash before fix)")
    func decodesMlpBiasDefaultWhenAbsent() throws {
        let data = Data(configWithoutMlpBiasJSON.utf8)
        // Before fix: throws DecodingError.keyNotFound — would crash model loading.
        // After fix: succeeds and mlpBias defaults to false (matches Python reference default).
        let config = try JSONDecoder().decode(GraniteConfiguration.self, from: data)
        #expect(config.mlpBias == false)
    }

    @Test("decodes required scalar fields correctly")
    func decodesRequiredFields() throws {
        let data = Data(fullConfigJSON.utf8)
        let config = try JSONDecoder().decode(GraniteConfiguration.self, from: data)
        #expect(config.hiddenSize == 2048)
        #expect(config.hiddenLayers == 32)
        #expect(config.intermediateSize == 8192)
        #expect(config.attentionHeads == 32)
        #expect(config.kvHeads == 8)
        #expect(config.vocabularySize == 49152)
        #expect(config.attentionBias == false)
    }

    @Test("ropeTheta defaults to 10_000_000 when absent")
    func decodeRopeThetaDefault() throws {
        let data = Data(configWithoutMlpBiasJSON.utf8)
        let config = try JSONDecoder().decode(GraniteConfiguration.self, from: data)
        #expect(config.ropeTheta == 10_000_000.0)
    }

    @Test("tieWordEmbeddings defaults to true when absent")
    func decodeTieWordEmbeddingsDefault() throws {
        let data = Data(configWithoutMlpBiasJSON.utf8)
        let config = try JSONDecoder().decode(GraniteConfiguration.self, from: data)
        #expect(config.tieWordEmbeddings == true)
    }
}
