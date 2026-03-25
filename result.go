package faceauth

// MatchStatus は顔照合結果のステータス。
type MatchStatus string

const (
	MatchStatusMatch         MatchStatus = "match"
	MatchStatusLowConfidence MatchStatus = "low_confidence"
	MatchStatusNonMatch      MatchStatus = "non_match"
	MatchStatusLivenessFail  MatchStatus = "liveness_fail"
	MatchStatusNoFace        MatchStatus = "no_face"
)

// MatchResult は顔照合の結果。ロックアウトやチャレンジ管理とは無関係な純粋な照合結果。
type MatchResult struct {
	// Status は照合ステータス。
	Status MatchStatus

	// Score はコサイン類似度。ライブネス失敗等で未計算の場合はnil。
	Score *float64

	// LiveFrames はライブネス通過したフレーム数。
	LiveFrames int
}
