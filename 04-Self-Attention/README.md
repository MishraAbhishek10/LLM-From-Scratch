# Character-Level Language Models: From Self-Attention to Multi-Head Attention

This project documents the progression of three character-level language
models trained from random initialization on the names dataset. Each
experiment builds on the previous architecture to study how attention
and feed-forward layers affect next-character prediction.

## Dataset and shared experimental setup

-   **Task:** Character-level next-token prediction.
-   **Dataset:** Names dataset (`names.txt`) By Andrej Karpathy , containing 32,033 names.
-   **Vocabulary:** 27 characters, including `.` as the start/end token.
-   **Context length:** 16 characters.
-   **Batch size:** 32.
-   **Training steps:** 50,000 per model.
-   **Embedding dimension:** 64.
-   **Training objective:** Cross-entropy loss over next-character
    predictions.
-   **Initialization:** Each model is initialized with fresh, randomly
    initialized weights.

The models are evaluated using training loss, validation loss, test
loss, test perplexity, and test accuracy. Generated names provide a
qualitative view of what each model has learned.

------------------------------------------------------------------------

## 1. Single-Head Causal Self-Attention

### Architecture

The first model introduces causal self-attention to the character-level
language model.

1.  **Token embedding:** Maps each character ID into a 64-dimensional
    vector.
2.  **Positional embedding:** Adds position information to each token
    representation.
3.  **Single-head causal self-attention:** Projects the 64-dimensional
    representation into Query, Key, and Value vectors of dimension 32.
    Scaled dot-product attention computes how much each position should
    attend to earlier positions. A causal mask prevents a position from
    looking at future characters.
4.  **Language-model head:** Maps the 32-dimensional attention output to
    27 vocabulary logits for next-character prediction.

**Architecture flow**

<p align="center">
  <img src="Images/Single_Head_Casual_Self_Attention_Archi.png" width="700">
  <br>
  <b>Figure 1: Single-Head Causal Self-Attention Architecture</b>
</p>

`Token Embedding + Positional Embedding (64) → Causal Self-Attention (64 → 32) → Linear Language-Model Head (32 → 27)`

This baseline contains one attention head and no feed-forward network
after attention.

<p align="center">
  <img src="images/self_attention.png" width="700">
  <br>
  <b>Figure 1: Single-Head Causal Self-Attention Architecture</b>
</p>

### Configuration and results

  Metric                   Result
  --------------------- ---------
  Vocabulary size              27
  Context length               16
  Embedding dimension          64
  Attention dimension          32
  Attention heads               1
  Training steps           50,000
  Total parameters          9,787
  Training loss            2.3281
  Validation loss          2.3345
  Test loss                2.3403
  Test perplexity         10.3844
  Test accuracy            27.44%

### Observation

<p align="center">
  <img src="images/self_attention.png" width="700">
  <br>
  <b>Figure 1: Single-Head Causal Self-Attention Architecture</b>
</p>

This model learns to use preceding characters when predicting the next
character. It establishes the attention-based baseline for the following
experiments. Its single attention head produces one attention-based
representation for each position.


------------------------------------------------------------------------

## 2. Single-Head Self-Attention + Feed-Forward Network

### Why this model was introduced

The second experiment keeps the same single-head causal self-attention
mechanism and adds a position-wise feed-forward network after attention.
The goal is to give the model a nonlinear transformation stage for
processing each attention output.

### Architecture

1.  **Token and positional embeddings:** Produce 64-dimensional
    character representations.
2.  **Single-head causal self-attention:** Uses Query, Key, and Value
    projections to produce a 32-dimensional attention output. The causal
    mask prevents access to future positions.
3.  **Feed-forward network:** Applies two linear transformations with a
    ReLU activation between them. Since the attention output dimension
    is 32, the FFN expands it fourfold and projects it back:
    -   First linear layer: `32 → 128`
    -   ReLU activation
    -   Second linear layer: `128 → 32`
4.  **Language-model head:** Maps the 32-dimensional FFN output to 27
    vocabulary logits.

**Architecture flow**

<p align="center">
  <img src="Images/Single_Head_Casual_Self_Attention_FeedForward_Archi.png" width="700">
  <br>
  <b>Figure 1: Single-Head Causal Self-Attention + Feed Forward Architecture</b>
</p>

`Token Embedding + Positional Embedding (64) → Single-Head Causal Self-Attention (64 → 32) → FFN (32 → 128 → 32) → Linear Head (32 → 27)`

The FFN is applied independently at each sequence position. This
implementation is a simple attention-plus-FFN model; it does not include
residual connections or Layer Normalization.

<p align="center">
  <img src="images/self_attention.png" width="700">
  <br>
  <b>Figure 1: Single-Head Causal Self-Attention Architecture</b>
</p>


### Configuration and results

  Metric                         Result
  --------------------- ---------------
  Vocabulary size                    27
  Context length                     16
  Embedding dimension                64
  Attention dimension                32
  Attention heads                     1
  FFN dimensions          32 → 128 → 32
  Training steps                 50,000
  Total parameters               18,139
  Training loss                  2.1219
  Validation loss                2.1405
  Test loss                      2.1433
  Test perplexity                8.5273
  Test accuracy                  32.64%

### Observation

<p align="center">
  <img src="images/self_attention.png" width="700">
  <br>
  <b>Figure 1: Single-Head Causal Self-Attention Architecture</b>
</p>

Compared with the first model, adding the FFN increased the parameter
count from 9,787 to 18,139. Test loss decreased from 2.3403 to 2.1433,
perplexity decreased from 10.3844 to 8.5273, and test accuracy increased
from 27.44% to 32.64%.

In this experiment, the added nonlinear processing capacity improved
next-character prediction on the held-out test batches.

------------------------------------------------------------------------

## 3. Multi-Head Causal Self-Attention + Feed-Forward Network

### Why this model was introduced

The third experiment replaces the single attention head with four
parallel causal attention heads. Each head learns its own Query, Key,
and Value projections. The head outputs are concatenated and passed
through an output projection before the feed-forward network.

This allows the model to learn multiple attention patterns in parallel
rather than relying on a single attention head.

### Architecture


1.  **Token and positional embeddings:** Produce 64-dimensional
    representations.
2.  **Four causal self-attention heads:**
    -   Model dimension: 64
    -   Number of heads: 4
    -   Dimension per head: 16
    -   Each head independently computes causal scaled dot-product
        attention.
    -   A causal mask prevents each position from attending to future
        positions.
3.  **Concatenation and output projection:** The four 16-dimensional
    head outputs are concatenated to form a 64-dimensional
    representation (`4 × 16 = 64`). A learned linear output projection
    transforms the concatenated representation.
4.  **Feed-forward network:** Expands the 64-dimensional representation
    to 256 dimensions, applies ReLU, and projects it back to 64:
    -   First linear layer: `64 → 256`
    -   ReLU activation
    -   Second linear layer: `256 → 64`
5.  **Language-model head:** Maps the 64-dimensional output to 27
    vocabulary logits.

**Architecture flow**

<p align="center">
  <img src="Images/Multihead_Casual_Self_Attention_Archi.png" width="700">
  <br>
  <b>Figure 1: Multi-Head Causal Self-Attention Architecture</b>
</p>

`Token Embedding + Positional Embedding (64) → 4 Causal Attention Heads (16 dimensions each) → Concatenate (64) → Output Projection (64) → FFN (64 → 256 → 64) → Linear Head (64 → 27)`

As in the second experiment, this implementation does not include
residual connections or Layer Normalization.

### Configuration and results

  Metric                                      Result
  ---------------------------------- ---------------
  Vocabulary size                                 27
  Context length                                  16
  Embedding dimension                             64
  Number of attention heads                        4
  Dimension per head                              16
  Concatenated attention dimension                64
  FFN dimensions                       64 → 256 → 64
  Training steps                              50,000
  Total parameters                            54,043
  Training loss                               1.9843
  Validation loss                             2.0787
  Test loss                                   2.0850
  Test perplexity                             8.0449
  Test accuracy                               34.63%

### Observation

<p align="center">
  <img src="images/self_attention.png" width="700">
  <br>
  <b>Figure 1: Single-Head Causal Self-Attention Architecture</b>
</p>

The four-head model achieved the best test metrics among these three
experiments: the lowest test loss and perplexity, and the highest test
accuracy. It also has the largest parameter count.

The results suggest that, for this dataset and setup, combining multiple
attention heads with a feed-forward network captured useful patterns for
next-character prediction. However, this improvement comes with a
substantial increase in model size.

------------------------------------------------------------------------

## 4. Comparison of all three models

  -----------------------------------------------------------------------
  Metric                Single-Head        Single-Head         Multi-Head
                          Attention    Attention + FFN    Attention + FFN
  -------------- ------------------ ------------------ ------------------
  Attention                       1                  1                  4
  heads                                                

  Dimension per                  32                 32        16 per head
  head /                                               
  attention                                            
  output                                               

  FFN                            No                Yes                Yes

  FFN dimensions                ---      32 → 128 → 32      64 → 256 → 64

  Total                       9,787             18,139             54,043
  parameters                                           

  Training loss              2.3281             2.1219             1.9843

  Validation                 2.3345             2.1405             2.0787
  loss                                                 

  Test loss                  2.3403             2.1433         **2.0850**

  Test                      10.3844             8.5273         **8.0449**
  perplexity                                           

  Test accuracy              27.44%             32.64%         **34.63%**
  -----------------------------------------------------------------------

### Key outcomes

1.  **Adding a feed-forward network helped:** The second model improved
    test accuracy by 5.20 percentage points over the single-head
    attention baseline, while reducing test loss and perplexity.
2.  **Using multiple attention heads improved the result further:** The
    third model increased test accuracy by another 1.99 percentage
    points over the single-head attention + FFN model.
3.  **The best measured test performance came from the multi-head
    model:** It achieved 34.63% test accuracy, 2.0850 test loss, and
    8.0449 perplexity.
4.  **Model capacity increased substantially:** Parameter count rose
    from 9,787 to 18,139 and then to 54,043. The performance gains
    therefore came with increased model size and computation.
5.  **Validation and test results are close:** The third model's
    validation loss (2.0787) and test loss (2.0850) are close,
    suggesting similar performance on these held-out evaluations.

### Important note about interpreting the comparison

These experiments use the same reported dataset task, context length,
batch size, embedding dimension, and number of training steps, but the
architectures have different parameter counts. Therefore, this is an
architectural progression, not a parameter-matched benchmark. Small
differences in random initialization, data ordering, sampled evaluation
batches, or train/validation/test splits can also affect the metrics.
The results should be interpreted as the outcomes of these particular
runs rather than a universal guarantee that one architecture will always
perform better.

------------------------------------------------------------------------

## 5. What comes next: Transformer and GPT

These three experiments build the core intuition behind attention-based
language models:

-   A single attention head learns one set of attention relationships.
-   A feed-forward network adds nonlinear processing to each position's
    representation.
-   Multiple attention heads learn several attention patterns in
    parallel and combine their outputs.

The next stage is to implement a more complete Transformer block,
introducing residual connections and Layer Normalization, and then stack
Transformer blocks to build a small GPT model from random
initialization.

The GPT implementation will be developed separately from these
experimental notebooks.
