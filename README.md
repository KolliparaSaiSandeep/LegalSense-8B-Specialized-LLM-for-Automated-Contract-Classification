# ⚖️ LegalSense-8B: Specialized LLM for Legal Intelligence

> **"Bridging the Gap Between General AI and Legal Precision: A QLoRA-Optimized LLM for Multi-Class Contract Classification."**

---

## 📌 Project Overview
**LegalSense-8B** is a domain-specific Large Language Model (LLM) fine-tuned to automate the classification of complex contract provisions. By adapting **Llama-3-8B** to the **LexGLUE/LEDGAR** benchmark, this project transforms a general-purpose model into a specialized legal auditor capable of identifying **100+ distinct legal categories**.

## 🚀 Core Technical Contributions

* **Model Optimization & PEFT:** Fine-tuned **Llama-3-8B** using **QLoRA (4-bit quantization)** and the **Unsloth** framework, reducing VRAM consumption by **60%** and enabling high-speed domain adaptation on a single NVIDIA T4 GPU.
* **High-Cardinality Classification:** Engineered a **Supervised Fine-Tuning (SFT)** pipeline to categorize 60,000+ legal provisions into **100+ distinct classes** (e.g., *Indemnification, Governing Law, Force Majeure*).
* **Resource Management:** Orchestrated training using **Gradient Accumulation** and **8-bit AdamW optimization**, simulating larger batch sizes to ensure stable convergence under strict hardware constraints.

---

## 🛠️ Technical Specifications

### 1. Fine-Tuning Architecture (PEFT)
We utilize Parameter-Efficient Fine-Tuning (PEFT) by injecting trainable Low-Rank adapters into the attention projections. This allows us to update only a fraction of the parameters:

$$W_{updated} = W_{frozen} + \Delta W = W_{frozen} + BA$$

Where:
* $W_{frozen} \in \mathbb{R}^{d \times k}$ are the original pre-trained weights.
* $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$ are the low-rank matrices with rank $r=16$.

### 2. Optimization Objective
The model was optimized using a standard Cross-Entropy loss over the $C$ legal categories ($C=102$):

$$\mathcal{L} = -\sum_{i=1}^{C} y_i \log(\hat{y}_i)$$

### 3. Training Hyperparameters
| Parameter | Value |
| :--- | :--- |
| **Precision** | 4-bit Quantized (BitsAndBytes) |
| **Rank (r)** | 16 |
| **Alpha ($\alpha$)** | 16 |
| **Learning Rate** | $2 \times 10^{-4}$ |
| **Batch Size** | 2 (Accumulation Steps: 4) |

---

## 📊 Evaluation Logic
Due to the high cardinality of the LEDGAR dataset, performance is measured using the **Macro F1-Score**. This ensures that the model is penalized for failing on rare legal clauses, preventing bias toward common "Miscellaneous" categories.



## 📂 Installation & Usage

```bash
# Install required libraries
pip install unsloth torch transformers trl
