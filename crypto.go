package faceauth

// Encryptor はAES-256-GCMによる暗号化/復号を行う。
type Encryptor interface {
	Encrypt(plaintext []byte) (ciphertext, iv []byte, err error)
	Decrypt(ciphertext, iv []byte) (plaintext []byte, err error)
}
