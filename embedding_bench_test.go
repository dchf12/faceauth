package faceauth

import (
	"math/rand/v2"
	"testing"
)

func randomEmbedding() FaceEmbedding {
	emb := make(FaceEmbedding, EmbeddingDim)
	for i := range emb {
		emb[i] = rand.Float32()*2 - 1
	}
	return emb
}

func BenchmarkCosineSimilarity(b *testing.B) {
	a := randomEmbedding()
	c := randomEmbedding()
	b.ResetTimer()
	for b.Loop() {
		CosineSimilarity(a, c)
	}
}

func BenchmarkAverage(b *testing.B) {
	embeddings := make([]FaceEmbedding, 5)
	for i := range embeddings {
		embeddings[i] = randomEmbedding()
	}
	b.ResetTimer()
	for b.Loop() {
		Average(embeddings)
	}
}

func BenchmarkL2Normalize(b *testing.B) {
	emb := randomEmbedding()
	b.ResetTimer()
	for b.Loop() {
		L2Normalize(emb)
	}
}

func BenchmarkToBytes(b *testing.B) {
	emb := randomEmbedding()
	b.ResetTimer()
	for b.Loop() {
		emb.ToBytes()
	}
}

func BenchmarkEmbeddingFromBytes(b *testing.B) {
	emb := randomEmbedding()
	data := emb.ToBytes()
	b.ResetTimer()
	for b.Loop() {
		EmbeddingFromBytes(data)
	}
}
