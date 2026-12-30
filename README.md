# Assignment 5: Build and Train a GPT Model

> **Getting your repository:** GitHub will email you an invitation to your own private repository ([details below](#getting-your-repository))
>
> **Due:** February 22, 2027 at 11:59 PM EST
>
> Do your work in the notebook that's already in your repository (I recommend using Google Colab), then save it back to your repository before the deadline.

---

## Overview

What does it take to get a computer to write a sentence it has never seen before? In this assignment you'll find out by building a GPT (Generative Pre-trained Transformer) model, training it on text that you choose, and then poking around inside of it to see what it learned.

GPT models are "decoder-only" transformers: they read some text, guess the next token, add their guess to the end of the text, and then do it all over again. Building one yourself means working out the details of self-attention, positional encodings, and layer normalization, and also dealing with the (sometimes finicky) process of training.

I designed this to be about a week of work, and you'll have two weeks to do it (February 8 to February 22). That assumes you're using AI tools (e.g., ChatGPT, Claude, or GitHub Copilot) to help you write and debug your code. Training takes a while, and things often go wrong the first time, so please don't leave it for the last few days!

## Learning Objectives

By the end of this assignment, you will be able to:

1. Implement the components of a transformer, including multi-head self-attention, feed-forward networks, layer normalization, and residual connections
2. Explain autoregressive language modeling, and how GPT models generate text one token at a time
3. Implement causal (masked) self-attention, so that the model can only attend to previous tokens
4. Design and implement positional encodings that tell the model where each token is
5. Build a training pipeline, including data loading, batching, computing the loss, and optimization
6. Generate text using greedy decoding, temperature sampling, top-k sampling, and nucleus (top-p) sampling
7. Analyze what a model has learned by visualizing its attention patterns and token embeddings
8. Compare your model's performance with an established model like GPT-2
9. Explain the trade-offs between model size, training time, and the quality of the generated text

## Background

### The Transformer Architecture

Transformers were introduced in a paper called "Attention is All You Need" (Vaswani et al., 2017), which replaced the recurrent networks that people had been using to model sequences with self-attention. The original transformer had an encoder and a decoder. GPT only uses the decoder, and it leaves out the cross-attention layers that would connect the two.

### Key Components

**Self-attention** lets each token draw on information from the tokens before it. It's computed as:

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
```

**Multi-head attention** runs several of these in parallel, so that each head can learn a different kind of relationship between tokens.

**Causal masking** hides the future. BERT's attention goes in both directions, but when GPT predicts token *i* it can only use the tokens at positions *j < i*. This is what makes the model autoregressive.

**Position encodings** are needed because attention, by itself, doesn't know what order the tokens are in. You can use sinusoidal encodings (as in the original paper) or learned embeddings (as in GPT).

**Feed-forward networks** come after attention. Each position goes through the same two linear transformations, with a non-linearity in between.

**Layer normalization and residual connections** keep training stable, and help gradients make their way through a deep network.

### The GPT Family

- **GPT** (Radford et al., 2018): Showed that pre-training followed by fine-tuning works well for NLP
- **GPT-2** (Radford et al., 2019): Showed that a larger model with more data can do many tasks zero-shot (i.e., without being shown any examples)
- **GPT-3** (Brown et al., 2020): Scaled up to 175B parameters, and could learn new tasks from a few examples
- **GPT-4** and beyond: Continued scaling, with changes to the architecture and training

## Your Task

You will implement, train, and analyze a GPT-style model. Here's each piece:

### 1. Implement Transformer Components

**a) Multi-Head Self-Attention with Causal Masking**
- Implement scaled dot-product attention
- Add a causal mask, so that no token can attend to future tokens
- Support multiple attention heads
- Include dropout for regularization

**b) Position-wise Feed-Forward Network**
- Implement a two-layer MLP with a GELU or ReLU activation
- This typically expands to 4x the model dimension and then back down

**c) Positional Encoding**
- Implement either learned positional embeddings (like GPT) or sinusoidal encodings (like the original transformer)
- Justify your choice

**d) Transformer Block**
- Combine attention and feed-forward layers with residual connections and layer normalization
- Decide whether to apply normalization before or after each layer ("pre-norm" or "post-norm"), and tell me why

**e) GPT Model**
- Stack multiple transformer blocks
- Add a token embedding layer
- Add a final linear layer that projects to the size of your vocabulary
- Implement the forward pass with a causal language modeling objective

### 2. Implement the Training Pipeline

**a) Data Preparation**
- Choose a dataset (see [Dataset Selection](#6-dataset-selection), below)
- Implement tokenization (you can use a pre-built tokenizer like GPT-2's BPE, which is what the template does)
- Create data loaders with proper batching
- Handle variable-length sequences appropriately

**b) Training Loop**
- Implement the cross-entropy loss for language modeling
- Use the AdamW optimizer with a learning rate schedule (consider cosine decay with warmup)
- Clip your gradients to prevent instability
- Track your training and validation loss
- Save checkpoints as you go, including the best one (which might not be the last one!)

**c) Hyperparameter Selection**

Tell me what you chose for each of these, and why:
- Model size (number of layers, hidden dimension, number of heads)
- Batch size and sequence length
- Learning rate and schedule
- Dropout rates
- Training steps/epochs

**d) An Experiment**
- Try an experiment (e.g., pick two different settings and compare them). What you test is up to you.

### 3. Generate Text with Multiple Sampling Strategies

Implement and compare these four methods:

- **Greedy decoding**: always pick the most likely next token
- **Temperature sampling**: sample from the probability distribution with an adjustable temperature (higher = more random)
- **Top-k sampling**: sample from only the k most likely tokens
- **Nucleus (top-p) sampling**: sample from the smallest set of tokens whose cumulative probability exceeds p

Generate samples with each method, and analyze their quality, diversity, and coherence. What works best for your model and dataset? Show the prompt and the settings alongside every example, so that I don't need to go digging through your code to find them. Also, either come up with some prompts that reveal something about your model (what does it do with total nonsense?), or try an unusual comparison.

### 4. Analyze Learned Representations

**a) Attention Pattern Visualization**
- Extract and visualize the attention weights from several layers and several heads, using examples that you think are interesting
- Analyze what patterns the different heads learn (e.g., do some attend to the previous token, to words of the same type, or to syntactic patterns?)
- Make sure your figures are easy to read (e.g., I should be able to see which words go with which rows)

**b) Token Embedding Analysis**
- Extract the learned token embeddings
- Visualize them in 2D or 3D using UMAP or t-SNE
- Identify clusters, and analyze which tokens are embedded close together
- Does your model learn meaningful semantic relationships?

**c) Something of Your Own**
- Add one figure or question that I didn't ask for

**d) Probing Tasks (Optional)**
- Design simple probing classifiers to test what linguistic information is encoded in the representations
- Examples: POS tagging, syntactic dependencies, semantic relationships

### 5. Compare with Pre-trained Models

**a) Load a Pre-trained Model**
- Load a comparable pre-trained model (e.g., GPT-2 small or DistilGPT-2)
- Make the comparison as fair as you can (similar size, and a similar data domain if possible)

**b) Quantitative Comparison**
- Compare the two models' perplexity on the same held-out test set. (Perplexity is e raised to the average cross-entropy loss per token. Lower is better.)
- Compare generation quality using metrics like:
  - Perplexity
  - Self-BLEU (how much your generated samples overlap with each other; lower scores mean more diversity)
  - Human evaluation (optional, but recommended)

One thing to watch out for: if your model and the pre-trained model use different tokenizers, you can't compare their perplexities directly. A perplexity "per token" means something different when the tokens aren't the same. You could use the same tokenizer for both models (that's one reason the template uses GPT-2's), or you could convert both scores to something shared (e.g., the average loss per character).

**c) Qualitative Analysis**
- Generate text from the same prompts with both models
- Analyze the differences in coherence, creativity, factual accuracy, and fluency
- What are the strengths and weaknesses of your model? Look for something that the numbers alone don't show (e.g., by reading through a bunch of the generated text)

### 6. Dataset Selection

Choose one of the following, or propose your own:

- **Code**: Python code from GitHub (filtered for quality). You could evaluate your model on code completion.
- **Stories and creative writing**: the WritingPrompts dataset from Reddit, children's stories, fan fiction, or short stories
- **Domain-specific text**: scientific papers (e.g., arXiv abstracts), news articles, Wikipedia articles, poetry, or song lyrics
- **Dialogue**: movie scripts, Reddit conversations, or chat logs (appropriately anonymized)
- **Shakespeare or classic literature**: a smaller dataset with rich language. This is good for initial testing, and for trying out ideas quickly.

Pick something that interests you, and that's a sensible size for the model you're able to train. You don't need billions of tokens!

## Implementation Options

There are three ways to approach this. Whichever one you choose, I need to be able to see that you understand how your model works. Calling library functions without explaining what they do isn't enough.

### Option 1: From Scratch (Recommended)

Implement everything yourself using PyTorch or JAX. You'll control (and learn about) every component, but this option also takes the most time.

### Option 2: Using nanoGPT as a Starting Point

Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) is a small, readable GPT implementation. If you start from it, make sure that you understand every line. Then modify and extend it for your needs, and add your analyses and visualizations. Please also say in your notebook which parts came from nanoGPT.

### Option 3: Using Hugging Face Transformers

Use Hugging Face's data loading and training utilities, but implement your own attention mechanism or transformer block. You'll get results faster this way, and you can spend more of your time on experiments and analysis, but you'll get less practice with the implementation.

### Where Your Model's Code Should Go

For all three options, please put your model's code in the notebook itself. (In other words, copy the parts that you need into your notebook, rather than importing them from a repository that you've cloned.) The sizes of your model (vocabulary, embedding dimension, heads, layers, and context length) should be arguments, like they are in the template's `GPT` class. I'll be running some tests on a small, untrained copy of your model, and I can only make that copy if the code is there and the sizes can be changed.

## Technical Requirements

### Model Specifications

Your model should have at minimum:
- **4-12 transformer layers** (start small, and scale up if you have the resources)
- **4-8 attention heads**
- **Hidden dimension of 256-768** (depending on your computational resources)
- **Vocabulary size** appropriate for your tokenizer (typically 10K-50K)
- **Context window** of at least 128 tokens (256-512 preferred)

The template uses GPT-2's tokenizer, which has a vocabulary of about 50K tokens. It also includes a character-level tokenizer that you can switch to while you're debugging (it makes the model much smaller and faster). A character-level vocabulary is well below the minimum, though, so please switch back for the model that you turn in.

### Training Requirements

- Train for enough steps to see your loss fall and then level off (how many depends on your dataset and model size)
- Monitor both training and validation loss
- Use early stopping or checkpointing, based on your validation performance
- Track your loss, perplexity, and tokens/second. The loss and perplexity that you report should come from held-out text (i.e., text that your model never got to see during training).
- Your model should be trainable on Google Colab with a GPU (you can use gradient accumulation if you need larger effective batch sizes)

### Checkpoints

If your notebook trains your model from start to finish, you don't need to turn in a checkpoint. If training takes too long for that, you can train your model separately and load the checkpoint in your notebook. In that case your notebook still needs to include all of your training code, the training results, and an explanation of how you trained the model. The checkpoint also needs a public link (e.g., on the Hugging Face Hub, or on Google Drive with sharing set to "Anyone with the link"), because I can't open files that are private to you.

Please don't push checkpoints to your repository. GitHub refuses files that are over 100 MB, and one large file can block your whole submission. The `.gitignore` file in your repository skips the most common kinds of checkpoint files (e.g., `.pt` and `.safetensors`) and anything in a folder called `checkpoints`.

### Code Quality

- Organize your code into functions and classes with clear names
- Write docstrings for all major functions and classes
- Use type hints where appropriate
- Keep it efficient (use vectorized operations, and avoid unnecessary loops)
- Be careful about memory (e.g., with large datasets, or by using gradient checkpointing if you need it)

## Deliverables

You'll turn in one notebook. It has five parts, and the points come from these:

### 1. Implementation (40%)

- A complete, working implementation of your GPT model, with all of the transformer components clearly implemented and explained
- A training pipeline with data loading, optimization, and checkpointing
- Text generation functions for all four sampling strategies
- An explanation of why you built your model the way you did. How did you decide to represent position? Where did you apply normalization? How large is your model?
- At least one choice of your own about the model's design or about the data
- Code that runs without errors on a fresh Colab instance

### 2. Training Results (20%)

- Labeled training and validation curves, showing your loss over time
- Validation metrics (loss and perplexity) that show your model is learning
- Your hyperparameter choices, and your reasons for them
- The experiment that you ran, and what you found
- A discussion of what happened during training (convergence, stability, and anything that went wrong)
- Enough detail that somebody else could repeat what you did (or your final checkpoint; see [above](#checkpoints))

### 3. Generated Examples (15%)

- Multiple examples of generated text from each sampling strategy, with their prompts and settings
- A comparison of the methods, including the quality, coherence, and diversity of what they generate
- A discussion of failures and other interesting behaviors

### 4. Analysis and Visualization (15%)

- Attention visualizations for several layers and heads, with your interpretation
- Token embedding visualizations, with your analysis
- What do the different layers and heads seem to be doing? What linguistic patterns did your model learn? Back up what you say with evidence, and if there are things you aren't sure about, say so.
- One figure or question of your own

### 5. Comparison with Baseline (10%)

- A quantitative comparison with a pre-trained model (perplexity and other metrics), using the same text for both. Show the results side by side (a table is fine).
- A qualitative comparison, with sample text from both models
- An honest assessment of your model's strengths and limitations
- A discussion of what might improve its performance

### 6. Markdown Explanations Throughout

This isn't a separate part (it counts toward each of the five parts above). Use markdown cells to explain your approach and your design decisions, the problems you ran into (and how you got past them), and what you learned.

Every figure needs a caption and an interpretation (i.e., what should I take away from looking at it?). Save your figures as ordinary pictures in the notebook (e.g., using matplotlib). An interactive figure (e.g., from plotly) won't show up when I look at your work, unless you also save a static copy of it in the notebook.

## Presenting Your Work (50 points)

You'll present this assignment during the X-hour on **Thursday, February 25 (12:15–1:05)**. You'll have about 10 minutes:

1. **Run your model live** (about 3 minutes, 10 points). Give it a few prompts, and show us what it writes, using the "Live demo" section of your notebook. Please also share a link, so that the whole class can try their own prompts.
2. **Walk us through part of your code** (about 5 minutes, 25 points). I'll choose the part at random, and you'll find out what it is when it's your turn. Everyone will get a different part. You'll put your notebook on the screen, and tell us what the idea is, how *your* code carries it out, what you tested, and how we can see that it works. You can run your code and draw on the whiteboard, but you won't be able to use notes or AI. Have your full notebook open and already run before class starts (the copy that you share for the demo won't have everything in it).
3. **Answer questions** from me and your classmates (about 2 minutes, 15 points).

The best way to prepare is to make sure that you understand how *all* of your notebook works. Try explaining each part out loud, without looking at your code!

### Sharing Your Demo

Your repository is private, so your classmates can't open it. To make a link that they can use:

1. In Colab, choose **File > Save a copy in Drive**.
2. In your full notebook, save your trained model to a file (the "Live demo" section has code for this), and put it somewhere with a [public link](#checkpoints).
3. In the copy, keep the imports, the tokenizer, your hyperparameters, your model's code, and the "Live demo" section. Delete everything else, including the training.
4. Uncomment the last line of the demo.
5. Click **Share**, change "Restricted" to "Anyone with the link", and copy the link.
6. Open the link in a private browser window to make sure that it opens. Then run the whole copy in a fresh session. It should be ready to use in less than 2 minutes.
7. Post your link on Discord on the day of the session, before 12:15.

If your notebook is late, or if you can't make it to the session, you'll present to me during an office hour within 1 week of the X-hour. The [syllabus](https://context-lab.com/llm-course/syllabus/) has the details.

---

## Evaluation Criteria

If you meet all of the requirements, you'll earn a solid "B." To move into (potential) "A" territory, you'll need to go above and beyond, or go especially deep into one or more parts of the assignment. If you're not sure what that might look like, please ask me!

Your notebook is scored out of 100 points, using the categories below. That score counts for 50 of the 100 points for this assignment, and your presentation is worth the other 50. For example, if you earn 90 points for your notebook and 43 for your presentation, your grade would be 0.5 × 90 + 43 = 88. Bonus points only count if you earn at least 20 of the 25 walkthrough points.

Your points come from the five parts above. Within each one, I'll weight your work as follows:

1. **Correctness of implementation (30%)**: Does your model follow the GPT design? Does attention use the causal mask properly? Does your training loop compute the loss and update the parameters correctly?
2. **Quality of training and results (25%)**: Does your model train and converge, with reasonable hyperparameters? Can I tell from the generated text that it learned something? Did you evaluate it on a validation set?
3. **Depth of analysis (25%)**: Did you look closely at the attention patterns, the visualizations, and the baseline comparison? Do you understand how your model behaves, and what it can't do?
4. **Code quality and documentation (10%)**: Is your code organized? Did you explain your design choices? Could somebody else reproduce your results?
5. **Creativity and insight (10%)**: Did you make choices of your own (e.g., an interesting dataset, experiment, visualization, or analysis)?

I won't re-train your model. Instead, I'll judge your training using the results that are saved in your notebook, so please make sure that your outputs are there when you turn it in! The [syllabus](https://context-lab.com/llm-course/syllabus/) explains how the rest of the grading process works.

## Extensions and Bonus Challenges

Each of these extensions is worth +1 point if you get it working and explain it, up to +5 in total (the assignment is out of 100). If an extension earns you a bonus, it won't also raise your creativity score.

### Architecture Modifications

- **Different positional encodings**: Try RoPE (Rotary Position Embeddings) or ALiBi
- **Alternative architectures**: Implement sparse attention, sliding window attention, or mixture of experts
- **Model scaling**: Try different model sizes and analyze scaling laws
- **Architecture improvements**: Add techniques like Flash Attention, grouped query attention, or RMSNorm

### Advanced Training

- **Curriculum learning**: Start with shorter sequences and gradually increase their length
- **Mixed precision training**: Use fp16 or bfloat16 for faster training
- **Distributed training**: Train across multiple GPUs if you have access to them
- **Data filtering**: Filter your dataset for quality

### Advanced Evaluation

- **Fine-tuning**: Fine-tune your model on a downstream task
- **RLHF (Reinforcement Learning from Human Feedback)**: Implement a simple version with a reward model
- **Instruction tuning**: Teach your model to follow instructions
- **Benchmark evaluation**: Test your model on standard NLP benchmarks

### Specialized Applications

- **Conditional generation**: Add control codes for style, topic, or format
- **Retrieval augmented generation**: Combine your model with a retrieval system
- **Multimodal**: Add image inputs (this one is very ambitious!)

### Interpretability

- **Attention intervention**: Modify attention patterns and observe the effects
- **Causal tracing**: Identify which components are responsible for specific predictions
- **Feature visualization**: What patterns activate specific neurons?

## Resources

### Essential Reading

- **"Attention is All You Need"** (Vaswani et al., 2017) - The transformer paper
  - [Paper](https://arxiv.org/abs/1706.03762)
  - [Annotated Transformer](http://nlp.seas.harvard.edu/2018/04/03/attention.html)

- **"Improving Language Understanding by Generative Pre-Training"** (Radford et al., 2018) - Original GPT
  - [Paper](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)

- **"Language Models are Unsupervised Multitask Learners"** (Radford et al., 2019) - GPT-2
  - [Paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

- **"Language Models are Few-Shot Learners"** (Brown et al., 2020) - GPT-3
  - [Paper](https://arxiv.org/abs/2005.14165)

### Video Resources

- **Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out"**
  - [YouTube Video](https://www.youtube.com/watch?v=kCc8FmEb1nY)
  - Builds a small GPT step by step

- **Hugging Face Course: Transformer Models**
  - [Course Link](https://huggingface.co/learn/nlp-course/chapter1/1)
  - Covers transformers and what you can do with them

### Code Resources

- **nanoGPT** by Andrej Karpathy
  - [GitHub](https://github.com/karpathy/nanoGPT)
  - A small GPT implementation in PyTorch

- **minGPT** by Andrej Karpathy
  - [GitHub](https://github.com/karpathy/minGPT)
  - Another small GPT implementation, with good documentation

- **Hugging Face Transformers**
  - [Documentation](https://huggingface.co/docs/transformers/index)
  - [GPT-2 Model Documentation](https://huggingface.co/docs/transformers/model_doc/gpt2)

- **The Illustrated Transformer** by Jay Alammar
  - [Blog Post](http://jalammar.github.io/illustrated-transformer/)
  - Explains transformers using lots of pictures

- **The Illustrated GPT-2** by Jay Alammar
  - [Blog Post](http://jalammar.github.io/illustrated-gpt2/)
  - The same idea, but for GPT-2

### Additional Papers

- **"BERT: Pre-training of Deep Bidirectional Transformers"** (Devlin et al., 2018)
  - A good contrast with GPT, which only looks backwards
  - [Paper](https://arxiv.org/abs/1810.04805)

- **"The Pile: An 800GB Dataset of Diverse Text"** (Gao et al., 2020)
  - What goes into a pre-training dataset
  - [Paper](https://arxiv.org/abs/2101.00027)

- **"Scaling Laws for Neural Language Models"** (Kaplan et al., 2020)
  - How model size affects performance
  - [Paper](https://arxiv.org/abs/2001.08361)

- **"Training Compute-Optimal Large Language Models"** (Hoffmann et al., 2022) - Chinchilla
  - How to trade off model size against the number of training tokens
  - [Paper](https://arxiv.org/abs/2203.15556)

### Tools and Libraries

- **PyTorch**: [pytorch.org](https://pytorch.org/)
- **Hugging Face Transformers**: [huggingface.co/transformers](https://huggingface.co/transformers)
- **Tokenizers**: [huggingface.co/docs/tokenizers](https://huggingface.co/docs/tokenizers)
- **Weights & Biases**: For experiment tracking [wandb.ai](https://wandb.ai/)
- **BERTViz**: For visualizing attention [github.com/jessevig/bertviz](https://github.com/jessevig/bertviz)

## Tips for Success

1. **Use AI.** Claude, ChatGPT, and GitHub Copilot can help you implement components you haven't built before, debug errors, write boilerplate and data processing code, and explain unfamiliar concepts or papers.
2. **Start small.** Debug with a tiny model (2-4 layers and a small hidden size). It's much easier to find a mistake when you only need to wait a few seconds to see it.
3. **Test each component on its own** before you put the whole model together. If something looks off, compare your code with nanoGPT.
4. **Overfit a small batch first.** If your model can't memorize a tiny amount of data, there's a bug somewhere (and more training won't fix it).
5. **Keep an eye on your loss.** If it turns into NaN or suddenly shoots up, stop and figure out why. Clipping your gradients helps with this, particularly early in training.
6. **Save checkpoints often.** Colab can disconnect in the middle of a run, and you don't want to lose hours of training.
7. **Write your explanations as you go**, while you still remember why you did what you did.

## Submission

### Getting Your Repository

I'll make a private repository for you for this assignment, and GitHub will email you an invitation. You'll need to accept the invitation before you can see your repository (or push anything to it). If you can't find the email, try checking your spam folder. Invitations run out after a week, so if yours stops working, please let me know and I'll send you another one.

Your repository will be called `ContextLab/gpt-llm-course-YOUR_USERNAME`, and it starts out as a copy of [this template](https://github.com/ContextLab/gpt-llm-course).

### Turning In Your Notebook

Your repository already has a notebook in it, called `Assignment5_GPT.ipynb`. That's the file you'll fill in and turn in. Please keep its name (and turn in just the one notebook), so that I know which file to grade!

**If you're working in Google Colab** (this is what I'd recommend):

1. Go to your repository on GitHub and click on `Assignment5_GPT.ipynb`. Then click the "Open in Colab" badge at the top.
2. Click **Copy to Drive** (at the top of the page). The badge opens the class template, which you can't save changes to, so do this *before* you start working.
3. Work on your copy. When you're ready to turn it in, choose **Runtime > Run all**, and make sure that everything runs without any errors.
4. Choose **File > Save a copy in GitHub**. Select your repository and the `main` branch, change the file path to `Assignment5_GPT.ipynb` (Colab adds "Copy_of_" to the beginning), and click **OK**.

The first time you do this, Colab will ask to connect to your GitHub account. If your repository isn't in the list, open Colab's settings (the gear icon), click **GitHub**, and check "Access private repositories and organizations".

**If you're working on your own computer**, clone your repository, work on the notebook there, and then push it:

```bash
git clone https://github.com/ContextLab/gpt-llm-course-YOUR_USERNAME.git
cd gpt-llm-course-YOUR_USERNAME
# ...work on Assignment5_GPT.ipynb, and save it with its outputs...
git add Assignment5_GPT.ipynb
git commit -m "Complete Assignment 5"
git push
```

If any of this is new to you, my [GitHub tutorial](https://github.com/ContextLab/llm-course/blob/main/admin/github-tutorial.md) goes through each step.

**However you turned it in, please check that it worked.** Open your repository on [github.com](https://github.com) and click on your notebook. You should see your finished work there, including the outputs of your code. If you can't see it, then I can't either! You don't need to turn in anything on Canvas.

### Deadline

This assignment is due on **February 22, 2027 at 11:59 PM EST**. I'll grade the last version you pushed before the deadline. Problem sets lose 10 points (out of 100) for each week late, rounded up to the nearest whole week. The [syllabus](https://context-lab.com/llm-course/syllabus/) has the details. Once you get your grade back, you can also revise your work and [ask for a regrade](https://github.com/ContextLab/llm-course/blob/main/admin/github-tutorial.md#asking-for-a-regrade) (once per problem set).

### AI Disclaimer Statement

Please fill in the "AI disclaimer" section at the end of your notebook. In a few sentences, tell me what you did versus what AI did. For example: *"I designed the experiments and wrote the discussion. Claude wrote the plotting code, which I tested and edited. I have reviewed everything in this submission."* If you didn't use AI, just say so.

### Before You Submit

Please check that your notebook:

- Runs without errors from a fresh start, on a clean Colab instance with a GPU runtime
- Installs everything it needs, and downloads its own data (and your checkpoint, if you're using one)
- Includes all of your code for the model, training, generation, and analysis, with markdown cells that explain each step
- Shows all of your results and figures
- Has a "Live demo" section that works
- Has a filled-in "AI disclaimer" section that also says who you worked with (if anyone)

## Academic Integrity

You may:
- Use AI tools (e.g., Claude, ChatGPT, or Copilot) to help with implementation and understanding
- Use implementations like nanoGPT as references, or as a starting point
- Talk through ideas with your classmates
- Ask questions in office hours or on Discord

You must:
- Understand all of the code you submit, no matter who (or what) wrote it
- Cite any code that you adapt from other sources
- Do your own analysis and write your own explanations
- Train your own model

Please don't copy an entire implementation without understanding it, or turn in somebody else's analysis, visualizations, or explanations as your own. If you're not sure whether something is OK, please ask me!
