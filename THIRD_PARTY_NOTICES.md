# Third-party notices

This repository contains original integration code. It downloads, imports, or interoperates with independent upstream projects; those components are not relicensed by this repository.

- Intel Linux NPU Driver — upstream license and notices: https://github.com/intel/linux-npu-driver
- OpenVINO — Apache License 2.0: https://github.com/openvinotoolkit/openvino
- OpenVINO GenAI — Apache License 2.0: https://github.com/openvinotoolkit/openvino.genai
- OpenVINO Whisper models — see each Hugging Face model card and original OpenAI Whisper license.
- Qwen3-Embedding 0.6B and its OpenVINO INT8 conversion — Apache License 2.0; see the Qwen and OpenVINO Hugging Face model cards.
- BGE Reranker Base and its OpenVINO INT8 conversion — MIT License; see the BAAI and OpenVINO Hugging Face model cards. Downloaded only when `scripts/download-models.py --with-reranker` is used.
- Open Model Zoo models — see https://github.com/openvinotoolkit/open_model_zoo
- MCP Python SDK — MIT License: https://github.com/modelcontextprotocol/python-sdk
- LiteParse — Apache License 2.0: https://github.com/run-llama/liteparse. Optional; installed only with the `documents` extra.
- OCRia-nano-1 (LlamaIndex) — modified Open RAIL-M licence with commercial-use limits: https://huggingface.co/llamaindex/OCRia-nano-1. Not distributed here; users download it themselves with `lit models pull ocria-nano` and accept its licence.
- Tesseract OCR — Apache License 2.0: https://github.com/tesseract-ocr/tesseract

Intel and Intel Core are trademarks of Intel Corporation or its subsidiaries. This is an unofficial community project and is not endorsed by Intel.
