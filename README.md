# faceauth

Go製の顔認証ライブラリ。ONNX Runtimeを使用したInsightFaceモデル（SCRFD + ArcFace）による顔検出・特徴量抽出・照合・ライブネス判定を提供する。

## 特徴

- **顔検出**: SCRFD (InsightFace buffalo_l) による高精度な顔検出 + NMS
- **顔認識**: ArcFace による512次元embedding抽出（L2正規化済み）
- **ライブネス判定**: embedding分散ベースの簡易判定（写真攻撃を検出）
- **暗号化テンプレート**: embeddingはAES-256-GCM等で暗号化して保存（暗号化実装は利用者が提供）
- **モデル整合性チェック**: SHA256によるONNXモデルファイルの検証

## インストール

```bash
go get github.com/dchf12/faceauth
```

### 前提条件

- Go 1.26+
- ONNX Runtime ライブラリ（`onnx`サブパッケージを使用する場合）
- InsightFace buffalo_l モデルファイル（`retinaface.onnx`, `arcface.onnx`）

#### ONNX Runtime のインストール

```bash
# macOS (Homebrew)
brew install onnxruntime

# Linux
# /usr/lib/libonnxruntime.so または /usr/local/lib/libonnxruntime.so に配置

# 環境変数で明示指定も可能
export ONNXRUNTIME_LIB_PATH=/path/to/libonnxruntime.dylib
```

## アーキテクチャ

```mermaid
graph TB
    App[アプリケーション] --> FA[faceauth<br/>ドメイン型・インターフェース・ユースケース]
    App --> ONNX[faceauth/onnx<br/>ONNX Runtime実装]
    ONNX --> FA

    subgraph "利用者が実装"
        ENC[Encryptor<br/>暗号化/復号]
        REPO[FaceTemplateRepo<br/>テンプレート永続化]
    end

    App --> ENC
    App --> REPO

    subgraph "onnxパッケージが提供"
        DET[FaceDetector<br/>SCRFD顔検出]
        REC[FaceRecognizer<br/>ArcFace特徴量抽出]
        LIV[LivenessChecker<br/>ライブネス判定]
    end

    ONNX --> DET
    ONNX --> REC
    ONNX --> LIV
```

### インターフェースの責務分担

| インターフェース | 責務 | 提供元 |
|---|---|---|
| `FaceDetector` | 画像から顔検出 | `onnx.NewDetector` |
| `FaceRecognizer` | 顔領域からembedding抽出 | `onnx.NewRecognizer` |
| `LivenessChecker` | フレーム群のライブネス判定 | `onnx.NewLivenessChecker` |
| `Encryptor` | embedding暗号化/復号 | **利用者が実装** |
| `FaceTemplateRepo` | テンプレート永続化 | **利用者が実装** |

## クイックスタート

### 1. 利用者が実装するインターフェース

```go
// Encryptor の実装例（AES-256-GCM）
type aesEncryptor struct {
    key []byte // 32 bytes
}

func (e *aesEncryptor) Encrypt(plaintext []byte) (ciphertext, iv []byte, err error) {
    block, err := aes.NewCipher(e.key)
    if err != nil {
        return nil, nil, err
    }
    gcm, err := cipher.NewGCM(block)
    if err != nil {
        return nil, nil, err
    }
    nonce := make([]byte, gcm.NonceSize())
    if _, err := io.ReadFull(rand.Reader, nonce); err != nil {
        return nil, nil, err
    }
    return gcm.Seal(nil, nonce, plaintext, nil), nonce, nil
}

func (e *aesEncryptor) Decrypt(ciphertext, iv []byte) ([]byte, error) {
    block, err := aes.NewCipher(e.key)
    if err != nil {
        return nil, err
    }
    gcm, err := cipher.NewGCM(block)
    if err != nil {
        return nil, err
    }
    return gcm.Open(nil, iv, ciphertext, nil)
}
```

```go
// FaceTemplateRepo の実装例（インメモリ）
type inMemoryRepo struct {
    mu   sync.RWMutex
    data map[string]faceauth.FaceTemplate
}

func (r *inMemoryRepo) Save(ctx context.Context, tpl faceauth.FaceTemplate) error {
    r.mu.Lock()
    defer r.mu.Unlock()
    r.data[tpl.UserID] = tpl
    return nil
}

func (r *inMemoryRepo) FindByUserID(ctx context.Context, userID string) (*faceauth.FaceTemplate, error) {
    r.mu.RLock()
    defer r.mu.RUnlock()
    tpl, ok := r.data[userID]
    if !ok {
        return nil, nil
    }
    return &tpl, nil
}

func (r *inMemoryRepo) Delete(ctx context.Context, userID string) error {
    r.mu.Lock()
    defer r.mu.Unlock()
    delete(r.data, userID)
    return nil
}
```

### 2. 初期化

```go
package main

import (
    "log"
    "path/filepath"

    "github.com/dchf12/faceauth"
    "github.com/dchf12/faceauth/onnx"
)

func main() {
    // ONNX Runtime 初期化
    if err := onnx.InitializeRuntime(""); err != nil {
        log.Fatal(err)
    }

    // モデルディレクトリの解決
    modelsDir := onnx.ResolveModelsDir("models")

    // （任意）モデルの整合性チェック
    if err := onnx.VerifyModelIntegrity(
        filepath.Join(modelsDir, onnx.RetinaModelFile),
        filepath.Join(modelsDir, onnx.ArcFaceModelFile),
    ); err != nil {
        log.Fatal(err)
    }

    // 顔検出器・認識器・ライブネスチェッカーの生成
    detector, err := onnx.NewDetector(filepath.Join(modelsDir, onnx.RetinaModelFile))
    if err != nil {
        log.Fatal(err)
    }
    recognizer, err := onnx.NewRecognizer(filepath.Join(modelsDir, onnx.ArcFaceModelFile))
    if err != nil {
        log.Fatal(err)
    }
    liveness := onnx.NewLivenessChecker()

    // 利用者側の実装
    encryptor := &aesEncryptor{key: loadEncryptionKey()}
    repo := &inMemoryRepo{data: make(map[string]faceauth.FaceTemplate)}

    // 設定（デフォルト値を使用する場合は faceauth.DefaultConfig()）
    cfg := faceauth.DefaultConfig()

    // Enroller / Verifier の生成
    enroller := faceauth.NewEnroller(repo, detector, recognizer, encryptor, cfg)
    verifier := faceauth.NewVerifier(repo, detector, recognizer, liveness, encryptor, cfg)

    _ = enroller
    _ = verifier
}
```

### 3. 顔登録（Enroll）

```go
// JPEG画像のフレームを複数枚用意
frames := [][]byte{jpegFrame1, jpegFrame2, jpegFrame3}

err := enroller.Enroll(ctx, "user-123", frames)
if err != nil {
    log.Fatal(err)
}
```

### 4. 顔照合（Verify）

```go
frames := [][]byte{jpegFrame1, jpegFrame2, jpegFrame3}

result, err := verifier.Verify(ctx, "user-123", frames)
if err != nil {
    log.Fatal(err)
}

switch result.Status {
case faceauth.MatchStatusMatch:
    fmt.Printf("認証成功 (score: %.4f)\n", *result.Score)
case faceauth.MatchStatusLowConfidence:
    fmt.Printf("低信頼度 (score: %.4f) - 再試行を推奨\n", *result.Score)
case faceauth.MatchStatusNonMatch:
    fmt.Printf("不一致 (score: %.4f)\n", *result.Score)
case faceauth.MatchStatusLivenessFail:
    fmt.Println("ライブネス判定失敗")
case faceauth.MatchStatusNoFace:
    fmt.Println("顔が検出されませんでした")
}
```

## 設定

`Config` で照合閾値やフレーム数を調整できる。

```go
cfg := faceauth.Config{
    SimilarityThresholdSuccess: 0.45, // この値以上 → match
    SimilarityThresholdUnclear: 0.35, // この値以上 → low_confidence、未満 → non_match
    MinEnrollFrames:            3,    // 登録に必要な最小フレーム数
    ModelVersion:               "arcface-r100",
}
```

ゼロ値のフィールドは `DefaultConfig()` の値で補完される。

## 照合結果（MatchResult）

| Status | 意味 | Score |
|---|---|---|
| `match` | 認証成功（類似度 >= 0.45） | あり |
| `low_confidence` | 不確定（0.35 <= 類似度 < 0.45） | あり |
| `non_match` | 不一致（類似度 < 0.35） | あり |
| `liveness_fail` | ライブネス判定失敗 | なし |
| `no_face` | 顔未検出 | なし |


## エラー

```go
var (
    faceauth.ErrNotAvailable          // ONNXモデル未ロード
    faceauth.ErrInsufficientFrames    // フレーム数不足
    faceauth.ErrNoFaceDetected        // 顔未検出
    faceauth.ErrTemplateNotRegistered // テンプレート未登録
)
```

```

## ライセンス

MIT
