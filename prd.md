# Product Requirements Document (PRD)

| **Project Name** | Project Bard-Mini (SLM MVP) |
| :--- | :--- |
| **Version** | 1.0 |
| **Status** | Draft |
| **Stakeholders** | Engineering (Jules), R&D |

---

## 1. Executive Summary
The goal of **Project Bard-Mini** is to build, train, and validate a decoder-only Transformer model ("Small Language Model") from scratch. This is a Proof of Concept (PoC) designed to demonstrate the fundamental mechanics of Generative AI—specifically Self-Attention mechanisms—using a controlled dataset (Tiny Shakespeare).

## 2. Problem Statement
To understand the scalability and architectural nuances of Large Language Models (LLMs), the team needs a clean, runnable, and educational baseline implementation of the Transformer architecture without the overhead of massive frameworks or pre-trained weights.

## 3. Goals & Scope

### 3.1 In-Scope (MVP)
* **Architecture:** Implementation of a GPT-style Decoder-only Transformer.
* **Tokenizer:** Character-level tokenizer (simple integer-to-char mapping).
* **Dataset:** "Tiny Shakespeare" (approx. 1MB text file).
* **Training:** Single-GPU (or CPU) training loop to convergence.
* **Inference:** Text generation capability (auto-complete) based on a seed prompt.

### 3.2 Out-of-Scope (Non-Goals)
* **Byte-Pair Encoding (BPE):** We will strictly use character-level tokens for simplicity in v1.
* **Multi-GPU Distribution:** The model must fit on a consumer-grade GPU or run slowly on CPU.
* **Chat Interface:** This is a text-completion model, not a chatbot (no RLHF or Instruction Tuning).
* **Production API:** The output is a local Python script/notebook, not a REST API.

## 4. Technical Specifications

### 4.1 Technology Stack
* **Language:** Python 3.8+
* **Core Framework:** PyTorch (latest stable release)
* **Hardware:** CUDA-capable GPU recommended; CPU fallback required.

### 4.2 Architecture Definition
The engineering team must implement the following components modularly:
1.  **Input Embeddings:**
    * `TokenEmbedding`: Learnable vector per character.
    * `PositionEmbedding`: Learnable vector per position in the sequence context.
2.  **Self-Attention Block:**
    * Mechanism: Multi-Head Self-Attention (MHSA).
    * Constraint: Must use causal masking (tril mask) so tokens cannot attend to future tokens.
3.  **Feed-Forward Network:**
    * Structure: Linear -> ReLU -> Linear.
4.  **Transformer Block:**
    * Composition: LayerNorm -> Attention -> Residual -> LayerNorm -> FeedForward -> Residual.

### 4.3 Default Hyperparameters (Baseline)
*For Jules to use in the initial config file:*
* `batch_size`: 32
* `block_size` (Context Length): 64
* `n_embd` (Vector Dim): 128
* `n_head`: 4
* `n_layer`: 4
* `dropout`: 0.2
* `learning_rate`: 3e-4

## 5. Functional Requirements (User Stories)

| ID | As a... | I want to... | So that... |
| :--- | :--- | :--- | :--- |
| **FR-01** | Developer | Load raw text data and convert it to tensor batches | The model has a stream of training data. |
| **FR-02** | Developer | Initialize a Transformer model with configurable depth/width | I can experiment with model size vs. performance. |
| **FR-03** | Researcher | View the training loss and validation loss during training | I know if the model is overfitting or learning. |
| **FR-04** | User | Input a seed string (e.g., "Romeo: ") | The model generates a continuation of the text. |
| **FR-05** | Developer | Save and load model checkpoints | I don't lose progress after long training runs. |

## 6. Development Phases (Draft Plan for Jules)

### Phase 1: Data Pipeline & Infrastructure
* **Task:** Implement `DataLoader`.
* **Deliverable:** Script that downloads `input.txt`, creates the vocab mapping (stoi/itos), and yields batches of `(x, y)` tensors.
* **Success Criteria:** Batch shapes match `(batch_size, block_size)`.

### Phase 2: Core Modules Implementation
* **Task:** Implement `Head` (Single Attention), `MultiHeadAttention`, and `FeedForward`.
* **Deliverable:** Unit tests verifying tensor shapes input/output are consistent.
* **Key Check:** Ensure the "tril" mask is correctly applied (future tokens masked with `-inf`).

### Phase 3: Assembly & Training Loop
* **Task:** Assemble `Block` and `GPT` class; build the optimization loop (`AdamW`).
* **Deliverable:** Runnable training script that prints loss every `eval_interval`.
* **Success Criteria:** Loss should visibly decrease from initial random entropy (~4.17) to < 2.5 within 1000 iterations.

### Phase 4: Generation & Evaluation
* **Task:** Implement the `generate()` function with temperature/sampling.
* **Deliverable:** Script that outputs 500 characters of generated Shakespeare.
* **Success Criteria:** Output contains recognizable English words and play-script formatting (e.g., "KING:").

## 7. Success Metrics
1.  **Stability:** Code runs without OOM (Out of Memory) errors on a standard 16GB RAM / 8GB VRAM setup.
2.  **Convergence:** Validation loss drops below **2.0** after 5000 iterations.
3.  **Coherence:** Generated text follows the structural format of a play (Speaker Name -> Line of text), even if the semantics are nonsense.

## 8. Risks & Mitigation
* **Risk:** Vanishing Gradients if the model gets too deep.
    * *Mitigation:* Ensure LayerNorm and Residual Connections are implemented exactly as specified in the "Attention Is All You Need" paper logic.
* **Risk:** Overfitting on such a small dataset.
    * *Mitigation:* Keep `dropout` at 0.2 initially; Implement early stopping if validation loss spikes.

---

### Note to Jules
*Please start with the provided hyperparameters in Section 4.3 for the "Base" configuration. I've stripped out the complexity of Byte-Pair Encoding (BPE) for this sprint. Let's stick to character-level encoding to get the architecture working first. We can swap in `tiktoken` in a future V2.*
