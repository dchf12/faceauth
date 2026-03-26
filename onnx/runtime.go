package onnx

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"

	ort "github.com/yalue/onnxruntime_go"
)

const (
	// RetinaModelFile はRetinaFace/SCRFDモデルのファイル名。
	RetinaModelFile = "retinaface.onnx"
	// ArcFaceModelFile はArcFaceモデルのファイル名。
	ArcFaceModelFile = "arcface.onnx"
)

var (
	// ErrONNXRuntimeNotInitialized はONNX Runtime初期化に失敗した場合に返される。
	ErrONNXRuntimeNotInitialized = errors.New("faceauth/onnx: runtime initialization failed")
	// ErrONNXRuntimeLibNotFound はONNX Runtimeライブラリが見つからない場合に返される。
	ErrONNXRuntimeLibNotFound = errors.New("faceauth/onnx: runtime library not found")
	// ErrUnsupportedTarget はサポート外のOSの場合に返される。
	ErrUnsupportedTarget = errors.New("faceauth/onnx: unsupported target")
)

var (
	ortInitOnce sync.Once
	ortInitErr  error
)

// InitializeRuntime はONNX Runtimeを初期化する。
// libPath が空の場合、環境変数 ONNXRUNTIME_LIB_PATH またはOS標準パスから探索する。
func InitializeRuntime(libPath string) error {
	ortInitOnce.Do(func() {
		resolved, candidates, err := resolveONNXRuntimeLibPath(libPath, os.Getenv("ONNXRUNTIME_LIB_PATH"), runtime.GOOS)
		if err != nil {
			if errors.Is(err, ErrONNXRuntimeLibNotFound) {
				if initErr := ort.InitializeEnvironment(); initErr == nil {
					return
				} else {
					ortInitErr = fmt.Errorf("%w (GOOS=%s, candidates=%s): %v", ErrONNXRuntimeLibNotFound, runtime.GOOS, strings.Join(candidates, ", "), initErr)
					return
				}
			}
			ortInitErr = err
			return
		}
		ort.SetSharedLibraryPath(resolved)
		if err := ort.InitializeEnvironment(); err != nil {
			ortInitErr = fmt.Errorf("%w (path=%s): %v", ErrONNXRuntimeNotInitialized, resolved, err)
		}
	})
	return ortInitErr
}

func resolveONNXRuntimeLibPath(explicitPath, envPath, goos string) (string, []string, error) {
	if explicitPath != "" {
		if fileExists(explicitPath) {
			return explicitPath, nil, nil
		}
		return "", []string{explicitPath}, fmt.Errorf("%w: explicit=%s", ErrONNXRuntimeLibNotFound, explicitPath)
	}

	if envPath != "" {
		if fileExists(envPath) {
			return envPath, nil, nil
		}
		return "", []string{envPath}, fmt.Errorf("%w: ONNXRUNTIME_LIB_PATH=%s", ErrONNXRuntimeLibNotFound, envPath)
	}

	candidates := append(bundledONNXRuntimeCandidates(goos), onnxRuntimeCandidates(goos)...)
	candidates = dedupeStrings(candidates)
	if len(candidates) == 0 {
		return "", nil, fmt.Errorf("%w: GOOS=%s", ErrUnsupportedTarget, goos)
	}

	for _, c := range candidates {
		if fileExists(c) {
			return c, candidates, nil
		}
	}
	return "", candidates, ErrONNXRuntimeLibNotFound
}

func bundledONNXRuntimeCandidates(goos string) []string {
	exePath, err := os.Executable()
	if err != nil || exePath == "" {
		return nil
	}

	exeDir := filepath.Dir(exePath)
	var candidates []string

	switch goos {
	case "darwin":
		frameworksDir := filepath.Clean(filepath.Join(exeDir, "..", "Frameworks"))
		candidates = append(candidates, filepath.Join(frameworksDir, "libonnxruntime.dylib"))
		if matches, globErr := filepath.Glob(filepath.Join(frameworksDir, "libonnxruntime*.dylib")); globErr == nil {
			candidates = append(candidates, matches...)
		}
	case "linux":
		candidates = append(candidates, filepath.Join(exeDir, "libonnxruntime.so"))
		if matches, globErr := filepath.Glob(filepath.Join(exeDir, "libonnxruntime*.so*")); globErr == nil {
			candidates = append(candidates, matches...)
		}
	case "windows":
		candidates = append(candidates, filepath.Join(exeDir, "onnxruntime.dll"))
	}

	return dedupeStrings(candidates)
}

func dedupeStrings(values []string) []string {
	out := make([]string, 0, len(values))
	for _, v := range values {
		if v == "" || slices.Contains(out, v) {
			continue
		}
		out = append(out, v)
	}
	return out
}

func onnxRuntimeCandidates(goos string) []string {
	switch goos {
	case "darwin":
		return []string{
			"/opt/homebrew/lib/libonnxruntime.dylib",
			"/usr/local/lib/libonnxruntime.dylib",
		}
	case "linux":
		return []string{
			"/usr/lib/libonnxruntime.so",
			"/usr/local/lib/libonnxruntime.so",
		}
	case "windows":
		return []string{
			`C:\Program Files\onnxruntime\lib\onnxruntime.dll`,
		}
	default:
		return nil
	}
}

// ResolveModelsDir はモデルディレクトリのパスを解決する。
func ResolveModelsDir(modelsDir string) string {
	hasModels := func(dir string) bool {
		return fileExists(filepath.Join(dir, RetinaModelFile)) &&
			fileExists(filepath.Join(dir, ArcFaceModelFile))
	}

	if modelsDir != "" {
		if hasModels(modelsDir) {
			return modelsDir
		}
		if !filepath.IsAbs(modelsDir) {
			for _, candidate := range execRelativeModelsDirs(modelsDir) {
				if hasModels(candidate) {
					return candidate
				}
			}
		}
		return modelsDir
	}

	for _, candidate := range execRelativeModelsDirs("models") {
		if hasModels(candidate) {
			return candidate
		}
	}
	return "models"
}

func execRelativeModelsDirs(subdir string) []string {
	exePath, err := os.Executable()
	if err != nil || exePath == "" {
		return nil
	}
	exeDir := filepath.Dir(exePath)
	candidates := []string{
		filepath.Join(exeDir, subdir),
	}
	resourcesDir := filepath.Clean(filepath.Join(exeDir, "..", "Resources", subdir))
	candidates = append(candidates, resourcesDir)
	return candidates
}

// FileExists はファイルが存在するかを返す。
func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// HasModels はモデルファイルが揃っているかを返す。
func HasModels(modelsDir string) bool {
	retinaPath := filepath.Join(modelsDir, RetinaModelFile)
	arcfacePath := filepath.Join(modelsDir, ArcFaceModelFile)
	return fileExists(retinaPath) && fileExists(arcfacePath)
}
