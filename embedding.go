package faceauth

import (
	"encoding/binary"
	"fmt"
	"math"
)

// EmbeddingDim はArcFaceの特徴量ベクトル次元数。
const EmbeddingDim = 512

// FaceEmbedding はArcFaceの512次元特徴量ベクトル。
type FaceEmbedding []float32

// Validate はembeddingの次元数が正しいかを検証する。
func (f FaceEmbedding) Validate() error {
	if len(f) != EmbeddingDim {
		return fmt.Errorf("invalid embedding dimension: got %d, want %d", len(f), EmbeddingDim)
	}
	return nil
}

// CosineSimilarity はL2正規化済みembedding間のコサイン類似度を計算する。
// L2正規化済みの場合、dot product = cosine similarity。
func CosineSimilarity(a, b FaceEmbedding) float32 {
	if len(a) != len(b) {
		return 0
	}
	b = b[:len(a)]
	var dot float32
	for i := range a {
		dot += a[i] * b[i]
	}
	return dot
}

// Average は複数のembeddingを平均化する。
func Average(embeddings []FaceEmbedding) FaceEmbedding {
	if len(embeddings) == 0 {
		return nil
	}
	dim := len(embeddings[0])
	avg := make(FaceEmbedding, dim)
	for _, emb := range embeddings {
		for j, v := range emb[:len(avg)] {
			avg[j] += v
		}
	}
	n := float32(len(embeddings))
	for j := range avg {
		avg[j] /= n
	}
	return avg
}

// L2Normalize は入力を変更せず、L2正規化済みの新しいembeddingを返す。
// 複数フレームの平均embeddingは単位ノルムが崩れるため再正規化が必要。
// ArcFaceの推論出力はモデル側でL2正規化済みのため、VerifyFace側での再正規化は不要。
func L2Normalize(emb FaceEmbedding) FaceEmbedding {
	var norm float64
	for _, v := range emb {
		norm += float64(v) * float64(v)
	}
	norm = math.Sqrt(norm)
	if norm < 1e-10 {
		return make(FaceEmbedding, len(emb))
	}
	result := make(FaceEmbedding, len(emb))
	for i, v := range emb {
		result[i] = float32(float64(v) / norm)
	}
	return result
}

// ToBytes はFaceEmbeddingをリトルエンディアンのバイト列に変換する。
func (f FaceEmbedding) ToBytes() []byte {
	buf := make([]byte, len(f)*4)
	b := buf
	for _, v := range f {
		binary.LittleEndian.PutUint32(b[:4], math.Float32bits(v))
		b = b[4:]
	}
	return buf
}

// EmbeddingFromBytes はバイト列をFaceEmbeddingに復元する。
func EmbeddingFromBytes(data []byte) FaceEmbedding {
	n := len(data) / 4
	emb := make(FaceEmbedding, n)
	d := data
	for i := range emb {
		emb[i] = math.Float32frombits(binary.LittleEndian.Uint32(d[:4]))
		d = d[4:]
	}
	return emb
}
