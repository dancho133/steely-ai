# Preservation and cleanup record

The repository is private and preserves the STEELY AI prototype. The Release `preservation-2026-09-11` contains two verified archives:

- `steely-complete-snapshot.zip`: 402 files from the project directory, including Git history, source, recordings, exports, and uncommitted work. SHA-256: `8e66b46257c6700aed9956f79e801d1e9d74f4e661bfa6814ea0250c81aa4863`.
- `steely-related-materials.zip`: 457 explicitly identified Antigravity task files, the hackathon PDFs, and the Desktop presentation. SHA-256: `23fbf3e46a8c183ed9535f7d12b7fe1a3ac603faeab22c4abf0e15b1efedda0f`.

Both archives were downloaded from GitHub and every file was checked against its manifest. The project repository was restored into a clean checkout and its focused tests passed (13 passed); a restored server started on port 8010 and returned `/api/status` with both local model checks available.

This record does not authorize deleting shared Antigravity application data, shared Ollama models, shared Python runtimes, or other projects. Those locations were observed to contain unrelated material or active processes.
