package faceauth

// Config は顔認証の設定。
type Config struct {
	// SimilarityThresholdSuccess はコサイン類似度の認証成功閾値。
	SimilarityThresholdSuccess float32

	// SimilarityThresholdUnclear はコサイン類似度の不確定閾値。
	// この値未満は明確な不一致と判定する。
	SimilarityThresholdUnclear float32

	// MinEnrollFrames は顔登録に必要な最小フレーム数。
	MinEnrollFrames int

	// ModelVersion は保存時に記録するモデルバージョン文字列。
	ModelVersion string
}

// DefaultConfig はデフォルト設定を返す。
func DefaultConfig() Config {
	return Config{
		SimilarityThresholdSuccess: 0.45,
		SimilarityThresholdUnclear: 0.35,
		MinEnrollFrames:            1,
		ModelVersion:               "arcface-r100",
	}
}

func (c Config) withDefaults() Config {
	if c.SimilarityThresholdSuccess == 0 {
		c.SimilarityThresholdSuccess = 0.45
	}
	if c.SimilarityThresholdUnclear == 0 {
		c.SimilarityThresholdUnclear = 0.35
	}
	if c.MinEnrollFrames <= 0 {
		c.MinEnrollFrames = 1
	}
	if c.ModelVersion == "" {
		c.ModelVersion = "arcface-r100"
	}
	return c
}
