package onnx

import (
	"context"
	"math"

	"github.com/dchf12/faceauth"
)

const (
	// MinFrames はライブネス判定に必要な最小フレーム数。
	MinFrames = 3

	// varianceThreshold はembedding分散の閾値。
	// これ以下だと静止画（写真攻撃）と判定する。
	varianceThreshold = 1e-7
)

var _ faceauth.LivenessChecker = (*livenessChecker)(nil)

type livenessChecker struct{}

// NewLivenessChecker はPhase 1のライブネスチェッカーを生成する。
// フレーム差分 + embedding分散による簡易判定。
func NewLivenessChecker() faceauth.LivenessChecker {
	return &livenessChecker{}
}

func (c *livenessChecker) Check(ctx context.Context, frames []faceauth.LivenessFrame) (faceauth.LivenessResult, error) {
	if len(frames) < MinFrames {
		return faceauth.LivenessResult{
			IsLive:     false,
			Confidence: 0,
			Reason:     faceauth.LivenessReasonInsufficientFrames,
		}, nil
	}

	variance := embeddingVariance(frames)
	confidence := float32(math.Min(1.0, variance/1e-4))

	if variance < varianceThreshold {
		return faceauth.LivenessResult{
			IsLive:     false,
			Confidence: confidence,
			Reason:     faceauth.LivenessReasonFail,
		}, nil
	}

	return faceauth.LivenessResult{
		IsLive:     true,
		Confidence: confidence,
		Reason:     faceauth.LivenessReasonOK,
	}, nil
}

// embeddingVariance は全フレームのembedding間の平均分散を計算する。
func embeddingVariance(frames []faceauth.LivenessFrame) float64 {
	if len(frames) < 2 {
		return 0
	}

	dim := len(frames[0].Embedding)
	if dim == 0 {
		return 0
	}

	mean := make([]float64, dim)
	for _, f := range frames {
		for j, v := range f.Embedding {
			mean[j] += float64(v)
		}
	}
	n := float64(len(frames))
	for j := range mean {
		mean[j] /= n
	}

	var totalVar float64
	for _, f := range frames {
		for j, v := range f.Embedding {
			diff := float64(v) - mean[j]
			totalVar += diff * diff
		}
	}
	return totalVar / (n * float64(dim))
}
