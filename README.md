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

I designed this to be about a week of work, and you'll have two weeks to do it (February 8 to February 22). That assumes you're using AI tools (e.g., Claude, ChatGPT, or Gemini) to help you write and debug your code. Training takes a while, and things often go wrong the first time, so please don't leave it for the last few days!

## Learning Objectives

By the end of this assignment, you will be able to:

- Implement the components of a transformer, including causal (masked) multi-head self-attention, positional encodings, feed-forward networks, layer normalization, and residual connections
- Explain autoregressive language modeling, and how GPT models generate text one token at a time
- Build a training pipeline, including data loading, batching, computing the loss, and optimization
- Generate text using greedy decoding, temperature sampling, top-k sampling, and nucleus (top-p) sampling
- Analyze what a model has learned by visualizing its attention patterns and token embeddings
- Compare your model with an established model like GPT-2, and explain the trade-offs between model size, training time, and the quality of the generated text

---

## Background

The original transformer (Vaswani et al., 2017) had an encoder and a decoder. GPT (Radford et al., 2018) only uses the decoder, and it leaves out the cross-attention layers that would connect the two. These are the pieces that you'll be working with:

- **Self-attention** lets each token draw on information from itself and from the tokens before it. It's computed as `Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V`. **Multi-head** attention runs several of these in parallel, so that each head can learn a different kind of relationship between tokens.
- **Causal masking** hides the future. BERT's attention goes in both directions, but when GPT predicts token *i* it can only use the tokens at positions *j < i*. (In your mask, each token *can* attend to itself: the output at position *i* is used to predict token *i + 1*.) This is what makes the model autoregressive.
- **Position encodings** are needed because attention, by itself, doesn't know what order the tokens are in.
- **Feed-forward networks** come after attention, and process each position separately.
- **Layer normalization and residual connections** keep training stable, and help gradients make their way through a deep network.

---

## Try It First

Before you write any code, spend 20 minutes or so with these demos. They run in your browser:

- **[Inside a transformer](https://context-lab.com/llm-course/demos/transformer/)** follows a sentence through GPT-2, one step at a time. (It downloads 133 MB the first time.) Run "Monday, Tuesday, Wednesday," and look at step 7. Then go to step 8, switch off attention, and watch "Thursday" disappear. Now try the same thing with "She lives in the United". Why does that one still work?
- **[Attention, up close](https://context-lab.com/llm-course/demos/attention/)** works through attention using numbers that are small enough to check by hand. In part 1, pick "robots" and untick "Hide later words". Where does its attention go? Hiding those words is what the causal mask that you'll be building does.
- **[GPT playground](https://context-lab.com/llm-course/demos/gpt-playground/)** shows what each sampling strategy does. In activity 1 (no download needed), set top-p to 0.90 and compare "Monday, Tuesday, Wednesday," with "the robots will bring". How many tokens are left each time? Then try top-k. In activity 3, look at what happens to greedy decoding.

---

## Dataset

Choose one of the following, or propose your own:

- **Code**: Python code from GitHub (filtered for quality). You could evaluate your model on code completion.
- **Stories and creative writing**: the WritingPrompts dataset from Reddit, children's stories, fan fiction, or short stories
- **Domain-specific text**: scientific papers (e.g., arXiv abstracts), news articles, Wikipedia articles, poetry, or song lyrics
- **Dialogue**: movie scripts, Reddit conversations, or chat logs (appropriately anonymized)
- **Shakespeare or classic literature**: a smaller dataset with rich language. This is good for initial testing, and for trying out ideas quickly.

Pick something that interests you, and that's a sensible size for the model you're able to train. You don't need billions of tokens!

---

## Part 1: Implementation (40 points)

### Your Model

1. **Multi-head self-attention with causal masking**: Implement scaled dot-product attention, with support for multiple heads. Add a causal mask, so that no token can attend to future tokens, and include dropout for regularization.
2. **Position-wise feed-forward network**: Implement a two-layer MLP with a GELU or ReLU activation. This typically expands to 4x the model dimension and then back down.
3. **Positional encoding**: Implement either learned positional embeddings (like GPT) or sinusoidal encodings (like the original transformer), and justify your choice.
4. **Transformer block**: Combine the attention and feed-forward layers with residual connections and layer normalization. Decide whether to apply normalization before or after each layer ("pre-norm" or "post-norm"), and tell me why.
5. **GPT model**: Add a token embedding layer, stack multiple transformer blocks, and add a final linear layer that projects to the size of your vocabulary. Implement the forward pass with a causal language modeling objective.

### Model Specifications

Your model needs at least:

- **4 transformer layers** (4-12 is a good range; start small, and scale up if you have the resources)
- **4 attention heads** (4-8 is a good range)
- **A hidden dimension of 256** (256-768 is a good range, depending on your computational resources). It needs to divide evenly by your number of heads.
- **A context window of 128 tokens** (256-512 is better)

Your vocabulary size depends on your tokenizer (it's typically 10K-50K tokens).

The template uses GPT-2's tokenizer, which has a vocabulary of about 50K tokens. It also includes a character-level tokenizer that you can switch to while you're debugging (it makes the model much smaller and faster). A character-level vocabulary is well below the minimum, though, so please switch back for the model that you turn in.

### Your Training Pipeline

For your data, implement tokenization (you can use a pre-built tokenizer like GPT-2's BPE, which is what the template does). Then create batches of training examples. The template cuts equal-length pieces out of one long text. If your dataset is made of separate documents (e.g., stories or abstracts), you could join them with GPT-2's `<|endoftext|>` token in between, or pad them (and leave the padding out of your loss).

Your training loop should:

- Compute the cross-entropy loss for language modeling
- Use the AdamW optimizer with a learning rate schedule (consider cosine decay with warmup)
- Clip your gradients to prevent instability
- Track your training and validation loss, your perplexity, and your tokens/second
- Save checkpoints as you go, including the best one (which might not be the last one!)
- Use early stopping or checkpointing, based on your validation performance

Your model should be trainable on Google Colab with a GPU (you can use gradient accumulation if you need larger effective batch sizes).

### Generating Text

Implement these four sampling strategies:

- **Greedy decoding**: always pick the most likely next token
- **Temperature sampling**: sample from the probability distribution with an adjustable temperature (higher = more random)
- **Top-k sampling**: sample from only the k most likely tokens
- **Nucleus (top-p) sampling**: sample from the smallest set of most likely tokens whose probabilities add up to at least p

### Choosing a Starting Point

There are three ways to approach this. Whichever one you choose, show me that you understand how your model works. Calling library functions without explaining what they do isn't enough.

- **Option 1: From scratch (recommended).** Implement everything yourself using PyTorch or JAX. You'll learn the most this way, but it also takes the most time.
- **Option 2: Using nanoGPT as a starting point.** [nanoGPT](https://github.com/karpathy/nanoGPT) is a small, readable GPT implementation. (Its author doesn't update it anymore, but it's still a good one to learn from.) Its attention layer uses a fast built-in function that doesn't give you the attention weights, so you'll need to change that for Part 4. If you start from it, make sure that you understand every line. Then modify and extend it, add your analyses and visualizations, and say in your notebook which parts came from nanoGPT.
- **Option 3: Using Hugging Face Transformers.** Use Hugging Face's data loading and training utilities, but implement your own attention mechanism or transformer block. You'll have more time for experiments and analysis, but you'll get less practice with the implementation.

### Where Your Model's Code Should Go

For all three options, please put your model's code in the notebook itself. (In other words, copy the parts that you need into your notebook, rather than importing them from a repository that you've cloned.) The sizes of your model (vocabulary, embedding dimension, heads, layers, and context length) should be arguments, like they are in the template's `GPT` class. I'll be running some tests on a small, untrained copy of your model, and I can only make that copy if the code is there and the sizes can be changed.

### Deliverables for Part 1
- Your complete, working GPT model, with every component explained, and code that runs without errors on a fresh Colab instance
- Your training pipeline, and functions for all four sampling strategies
- Your reasons for building your model the way you did (e.g., how you represent position, where you apply normalization, and how large your model is)
- At least one choice of your own about the model's design or about the data

---

## Part 2: Training Results (20 points)

Train until your *validation* loss stops improving (how many steps that takes depends on your dataset and model size). On a small dataset, your training loss will keep falling after that point, and your validation loss may start to go back up. That's overfitting, so keep the checkpoint with the lowest validation loss. The loss and perplexity that you report should come from held-out text (i.e., text that your model never got to see during training).

Tell me what you chose for each of your hyperparameters, and why: your model's size (number of layers, hidden dimension, and number of heads), batch size, sequence length, learning rate and schedule, dropout rates, and training steps or epochs.

Then try an experiment (e.g., pick two different settings and compare them). What you test is up to you.

### Training a Bigger Model (Optional)

You can do this whole assignment on Colab, and that's what I'd recommend starting with. If you'd like to train a bigger model than Colab can handle, you can also use clustrix and your Hugging Face seat, like you did in [Assignment 3](https://contextlab.github.io/llm-course/assignments/assignment-3/#running-it-on-hugging-face). Using it won't change your grade. Install clustrix with the first line below (the version that you'd get from `pip install clustrix` is too old). Log in the same way as before, and then choose a computer with a GPU:

```python
!pip install -q "clustrix[widget] @ git+https://github.com/ContextLab/clustrix@8b2168b6"

import clustrix
from clustrix import cluster

clustrix.configure(
    cluster_type="huggingface",
    hf_namespace="contextlab",
    hf_resource_group_id="auto",
    hf_flavor="t4-small",        # about 40 cents per hour
    hf_allow_gpu_flavors=True,
    hf_job_timeout="2h",         # stops the job if something goes wrong
)

@cluster(async_submit=True)
def train(settings):
    ...                          # import what you need, build your model, and train it
    weights = {name: w.cpu() for name, w in model.state_dict().items()}
    return weights, losses

job = train(settings)
weights, losses = job.get_result()
```

- **Put everything inside the function.** The other computer starts out empty, so your function needs to do its own imports, and download its own data.
- **Test it on Colab first**, using a tiny model and a few training steps. Then try a short job before you start a long one.
- **Return your weights and losses**, like in the example. Then you can save your model and plot your training curves in your notebook.
- **Keep an eye on your spending.** You can spend up to $2 on this assignment, which is about 5 hours of training. `clustrix.huggingface_spending()` tells you about how much you've used. (It adds up everything from this calendar month, so it might include some of your jobs from Assignment 3.)
- **If clustrix says that you have several resource groups**, it's because your final project team has its own group now. Copy the ID of your own group from the message (not your team's), and use it in place of `"auto"`.
- If you reach your limit, Hugging Face will stop your jobs and won't start new ones.

### Checkpoints

If your notebook trains your model from start to finish, you don't need to turn in a checkpoint. If training takes too long for that, you can train your model separately and load the checkpoint in your notebook. In that case your notebook still needs to include all of your training code, the training results, and an explanation of how you trained the model. The checkpoint also needs a public link, because I can't open files that are private to you. You can put it on Google Drive, using [the same steps as for your demo](#sharing-your-demo).

Please don't push checkpoints to your repository. GitHub refuses files that are over 100 MB, and one large file can block your whole submission. The `.gitignore` file in your repository skips the most common kinds of checkpoint files (e.g., `.pt` and `.safetensors`) and anything in a folder called `checkpoints`.

### Deliverables for Part 2
- Labeled training and validation curves, showing your loss over time
- Validation metrics (loss and perplexity) that show your model is learning
- Your hyperparameters (with your reasons), and your experiment (with what you found)
- A discussion of what happened during training (convergence, stability, and anything that went wrong)
- Enough detail that somebody else could repeat what you did (or your final checkpoint; see [above](#checkpoints))

---

## Part 3: Generated Examples (15 points)

Now see what your model writes! Generate samples with each sampling strategy, and work out which one works best for your model and dataset. Show the prompt and the settings alongside every example, so that I don't need to go digging through your code to find them.

Also, either come up with some prompts that reveal something about your model (what does it do with total nonsense?), or try an unusual comparison.

### Deliverables for Part 3
- Multiple examples from each strategy (with their prompts and settings), plus your own prompts or comparison
- A comparison of the quality, coherence, and diversity of what the strategies generate
- A discussion of failures and other interesting behaviors

---

## Part 4: Analysis and Visualization (15 points)

1. **Attention patterns.** Extract and visualize the attention weights from several layers and several heads, using examples that you think are interesting. What patterns do the different heads learn? (For example, do some attend to the previous token, to words of the same type, or to syntactic patterns?) Make sure your figures are easy to read (e.g., I should be able to see which words go with which rows).
2. **Token embeddings.** Extract the learned token embeddings, and visualize them in 2D or 3D using UMAP or t-SNE. Identify clusters, and analyze which tokens are embedded close together. Stick to tokens that show up often in your training text. (Most of GPT-2's 50,257 tokens will never appear in a small dataset, so your model can't learn much about them.) Does your model learn meaningful semantic relationships?
3. **Something of your own.** Add one figure or question that I didn't ask for.
4. **Probing tasks (optional).** Design simple probing classifiers to test what linguistic information is encoded in the representations (e.g., POS tagging, syntactic dependencies, or semantic relationships).

### Deliverables for Part 4
- Your attention and token embedding visualizations, with your interpretations
- An explanation of what the different layers and heads seem to be doing, and what linguistic patterns your model learned. Back up what you say with evidence, and if there are things you aren't sure about, say so.
- Your own figure or question

---

## Part 5: Comparison with Baseline (10 points)

Load a comparable pre-trained model (e.g., GPT-2 small or DistilGPT-2), and make the comparison as fair as you can (similar size, and a similar data domain if possible).

First, compare the numbers. Measure both models' perplexity on the same held-out test set. Use the same context length for both of them, since a model usually does better when it can see more (and GPT-2 can read up to 1,024 tokens at a time). (Perplexity is e raised to the average cross-entropy loss per token. Lower is better.) Then compare the quality of what they generate, using metrics like perplexity, Self-BLEU (how much your generated samples overlap with each other; lower scores mean more diversity), and human evaluation (optional, but recommended).

One thing to watch out for: if your model and the pre-trained model use different tokenizers, you can't compare their perplexities directly. (A perplexity "per token" means something different when the tokens aren't the same.) You could use the same tokenizer for both models (that's one reason the template uses GPT-2's), or you could convert both scores to something shared (e.g., the average loss per character).

Next, compare the text. Generate from the same prompts with both models, and analyze the differences in coherence, creativity, factual accuracy, and fluency. Look for something that the numbers alone don't show (e.g., by reading through a bunch of the generated text).

### Deliverables for Part 5
- A quantitative comparison (perplexity and other metrics), using the same text for both models. Show the results side by side (a table is fine).
- A qualitative comparison, with sample text from both models
- An honest assessment of your model's strengths and limitations, and what might improve its performance

---

## Submission Guidelines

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

Please fill in the "AI disclaimer" section at the end of your notebook. In a few sentences, tell me what you did versus what AI did. For example: *"I designed the experiments and wrote the discussion. Claude wrote the plotting code, which I tested and edited. I have reviewed everything in this submission."* If you didn't use AI, just say so. If you worked with anybody else, please list their names here too.

### Notebook Requirements

Your notebook should run without errors from a fresh start, on a clean Google Colab instance with a GPU runtime. That includes installing everything it needs and downloading its own data (and your checkpoint, if you're using one). Include all of your code for the model, training, generation, and analysis.

I won't re-train your model. Instead, I'll judge your training using the results that are saved in your notebook, so **please make sure that all of your outputs are there when you submit**.

**Explanations** count toward each of the five parts. Use markdown cells to explain each step, your approach and design decisions, the problems you ran into (and how you got past them), and what you learned.

**Figures** each need a caption and an interpretation (i.e., what should I take away from looking at it?). Save them as ordinary pictures in the notebook (e.g., using matplotlib). An interactive figure (e.g., from plotly) won't show up when I look at your work, unless you also save a static copy of it in the notebook.

**Code** should be organized into functions and classes with clear names. Write docstrings for all major functions and classes, and use type hints where appropriate. Keep it efficient (use vectorized operations, and avoid unnecessary loops), and be careful about memory (e.g., with large datasets, or by using gradient checkpointing if you need it).

### Before You Submit

- [ ] The notebook runs from start to finish without errors on a clean Colab instance with a GPU, and all of its outputs (including the figures) are saved
- [ ] It installs its own packages, and downloads its own data (and your checkpoint, if you're using one)
- [ ] Your model's code is in the notebook, its sizes are arguments, and it meets the minimum specifications
- [ ] There are training and validation curves, reasons for your hyperparameters, and an experiment
- [ ] There are examples from all four sampling strategies, with their prompts and settings
- [ ] There are attention and embedding visualizations, plus a figure or question of your own
- [ ] You've compared your model with a pre-trained model, using the same text for both
- [ ] Every figure has a caption and an interpretation, and markdown cells explain each step
- [ ] The "Live demo" section works
- [ ] The AI disclaimer is filled in, and says who you worked with (if anyone)

---

## Presenting Your Work (50 points)

You'll present this assignment during the X-hour on **Thursday, February 25 (12:15–1:05)**. You'll have about 10 minutes:

1. **Run your model live** (about 3 minutes, 10 points). Give it a few prompts, and show us what it writes, using the "Live demo" section of your notebook. Please also share a link, so that the whole class can try their own prompts.
2. **Walk us through part of your code** (about 5 minutes, 25 points). I'll choose the part at random, and you'll find out what it is when it's your turn. Everyone will get a different part. You'll put your notebook on the screen, and tell us what the idea is, how *your* code carries it out, what you tested, and how we can see that it works. You can run your code and draw on the whiteboard, but you won't be able to use notes or AI. Have your notebook open and already run before class starts.
3. **Answer questions** from me and your classmates (about 2 minutes, 15 points).

The best way to prepare is to make sure that you understand how *all* of your notebook works. Try explaining each part out loud, without looking at your code!

### Sharing Your Demo

You'll share the same notebook that you turn in, so you don't need to make a separate version. (My grading tools skip the "Live demo" section, so it won't affect your notebook's score.)

Training takes too long to do in class, so the "Live demo" section loads a model that you've already trained.

**Before you turn in your notebook, upload your model:**

1. Once your model is trained, run the cell at the end of Part 2 that saves it to a file called `demo.pt`.
2. In Colab, click the folder icon on the left side of the page. Find `demo.pt`, click the three dots next to it, and choose **Download**.
3. Go to [drive.google.com](https://drive.google.com), choose **New > File upload**, and pick the file you just downloaded.
4. In Google Drive, right-click `demo.pt` and choose **Share > Share**. Under **General access**, change "Restricted" to "Anyone with the link". (If you only see the name of your school or organization there, upload the file to a personal Google account instead.)
5. Click **Copy link**. You'll get something like `https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view?usp=sharing`. The ID is the part between `/d/` and `/view`. Here, that's `1AbCdEfGhIjKlMnOp`.
6. In the "Live demo" section of your notebook, paste the ID between the quotation marks: `DEMO_FILE_ID = "1AbCdEfGhIjKlMnOp"`.

If you change your model (e.g., its size) and train it again, you'll need to upload the new file. If you're only re-running the same notebook, you can keep the file you already uploaded.

**Then share your notebook:**

1. Open your copy of the notebook in Colab (the one in your Google Drive). Click **Share**, change "Restricted" to "Anyone with the link", and copy the link.
2. Test it the way your classmates will use it. Open the link in a private browser window, and sign in to Colab. Then run only the imports, the tokenizer, your hyperparameters, your model's code, and the "Live demo" section (but not the training). It should be ready to use in less than 2 minutes.
3. Post your link on Discord on the day of the session, before 12:15, and tell everybody which sections to run.

If your notebook is late, or if you can't make it to the session, you'll present to me during an office hour within 1 week of the X-hour. The [syllabus](https://context-lab.com/llm-course/syllabus/) has the details.

---

## Grading Rubric (100 points)

If you meet all of the requirements, you'll earn a solid "B." To move into (potential) "A" territory, you'll need to go above and beyond, or go especially deep into one or more parts of the assignment. If you're not sure what that might look like, please ask me!

Your notebook is scored out of 100 points, using the categories below. That score counts for 50 of the 100 points for this assignment, and your presentation is worth the other 50. For example, if you earn 90 points for your notebook and 43 for your presentation, your grade would be 0.5 × 90 + 43 = 88. Bonus points only count if you earn at least 20 of the 25 walkthrough points.

| Component | Points | Criteria |
|-|-|-|
| **Part 1: Implementation** | 40 | A working model, training pipeline, and four sampling strategies; a clear explanation of your design |
| **Part 2: Training Results** | 20 | Curves and validation metrics; reasons for your settings; an experiment |
| **Part 3: Generated Examples** | 15 | Examples from every strategy; a comparison; a discussion of failures |
| **Part 4: Analysis and Visualization** | 15 | Readable figures; interpretations backed by evidence; something of your own |
| **Part 5: Comparison with Baseline** | 10 | Quantitative and qualitative comparisons; an honest assessment |

Within each part, I'll weight your work as follows:

| What I'll look at | Weight | Questions I'll ask |
|-|-|-|
| **Correctness of implementation** | 30% | Does your model follow the GPT design? Does attention use the causal mask properly? Does your training loop compute the loss and update the parameters correctly? |
| **Quality of training and results** | 25% | Does your model train and converge, with reasonable hyperparameters? Can I tell from the generated text that it learned something? Did you evaluate it on a validation set? |
| **Depth of analysis** | 25% | Did you look closely at the attention patterns, the visualizations, and the baseline comparison? Do you understand how your model behaves, and what it can't do? |
| **Code quality and documentation** | 10% | Is your code organized? Did you explain your design choices? Could somebody else reproduce your results? |
| **Creativity and insight** | 10% | Did you make choices of your own (e.g., an interesting dataset, experiment, visualization, or analysis)? |

The [syllabus](https://context-lab.com/llm-course/syllabus/) explains how the rest of the grading process works.

**Bonus opportunities (+1 point each):**

You'll earn the point if you get the extension working and explain it:

- **Architecture**
  - Different positional encodings (RoPE or ALiBi)
  - Sparse attention, sliding window attention, or mixture of experts
  - Scaling laws (try different model sizes, and analyze what changes)
  - Flash Attention, grouped query attention, RMSNorm, or similar improvements
- **Training**
  - Curriculum learning (start with shorter sequences, and gradually increase their length)
  - Mixed precision training, using fp16 or bfloat16
  - Distributed training across multiple GPUs, if you have access to them
  - Filtering your dataset for quality
- **Evaluation**
  - Fine-tuning on a downstream task
  - A simple version of RLHF (Reinforcement Learning from Human Feedback), with a reward model
  - Instruction tuning (teach your model to follow instructions)
  - Testing your model on standard NLP benchmarks
- **Applications**
  - Conditional generation, using control codes for style, topic, or format
  - Retrieval augmented generation (combine your model with a retrieval system)
  - Image inputs (this one is very ambitious!)
- **Interpretability**
  - Modifying attention patterns, and observing the effects
  - Causal tracing (which components are responsible for specific predictions?)
  - Feature visualization (what patterns activate specific neurons?)

Bonus points are capped at +5 in total. If an extension earns you a bonus, it won't also raise your creativity score.

---

## Tips for Success

### Start Small

Debug with a tiny model (2-4 layers and a small hidden size). It's much easier to find a mistake when you only need to wait a few seconds to see it. Test each component on its own before you put the whole model together. If something looks off, compare your code with nanoGPT.

### When You're Training

- Overfit a small batch first. If your model can't memorize a tiny amount of data, there's a bug somewhere (and more training won't fix it).
- Check your loss before you start training. A model that hasn't learned anything should have a loss of about ln(vocabulary size), which is about 10.8 with GPT-2's tokenizer (or 4.2 with the character-level one). If yours starts out much higher, look for a bug. If it drops close to 0 right away, your model is probably seeing the future, so check your causal mask.
- Keep an eye on your loss. If it turns into NaN or suddenly shoots up, stop and figure out why.
- Save checkpoints often. Colab can disconnect in the middle of a run, and you don't want to lose hours of training.
- Write your explanations as you go, while you still remember why you did what you did.

### Recommended Timeline

| Day | Tasks |
|-|-|
| 1-2 | Choose a dataset, and build and test each component of your model |
| 3 | Write your training pipeline, and overfit a small batch |
| 4 | Train your model, and run your experiment |
| 5 | Generate and compare your examples, and visualize attention and embeddings |
| 6 | Compare your model with a pre-trained one, and finish your explanations |
| 7 | Clean up, check that everything runs, submit |

---

## Using AI

You're encouraged to use Claude, ChatGPT, Gemini, or any other AI tool (including models that run on your own computer) ([here's how to set one up](https://context-lab.com/llm-course/coding-agents/)) to:
- Implement components you haven't built before
- Debug errors
- Write boilerplate and data processing code
- Explain unfamiliar concepts or papers

You must:
- Understand all of the code you submit, no matter who (or what) wrote it
- Cite any code that you adapt from other sources
- Write your own explanations, analyses, and reflections, in your own words and without using AI
- Train your own model
- Tell me what AI did, in your [AI disclaimer](#ai-disclaimer-statement)

You can also use implementations like nanoGPT as references (or as a starting point), talk through ideas with your classmates, and ask questions in office hours or on Discord. Please don't copy an entire implementation without understanding it, or turn in somebody else's analysis, visualizations, or explanations as your own. If you're not sure whether something is OK, please ask me!

The [syllabus](https://context-lab.com/llm-course/syllabus/) has the full AI policy, including what happens if somebody doesn't follow it.

---

## Resources

### Key Libraries
- [PyTorch](https://pytorch.org/)
- [Hugging Face Transformers](https://huggingface.co/transformers) ([documentation](https://huggingface.co/docs/transformers/index), and the [GPT-2 page](https://huggingface.co/docs/transformers/model_doc/gpt2))
- [Tokenizers](https://huggingface.co/docs/tokenizers)
- [Weights & Biases](https://wandb.ai/) (for tracking experiments)
- [BERTViz](https://github.com/jessevig/bertviz) (for visualizing attention)

### Papers
- Vaswani et al. (2017). [Attention is All You Need](https://arxiv.org/abs/1706.03762)
- Radford et al. (2018). [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
- Radford et al. (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- Brown et al. (2020). [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- Devlin et al. (2018). [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805) (a good contrast with GPT, which only looks backwards)
- Gao et al. (2020). [The Pile: An 800GB Dataset of Diverse Text](https://arxiv.org/abs/2101.00027)
- Kaplan et al. (2020). [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- Hoffmann et al. (2022). [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (Chinchilla)

### Tutorials and Code
- [The Annotated Transformer](http://nlp.seas.harvard.edu/2018/04/03/attention.html) (the transformer paper, with code)
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/) and [The Illustrated GPT-2](http://jalammar.github.io/illustrated-gpt2/) by Jay Alammar (lots of pictures)
- [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY) by Andrej Karpathy (video)
- [Hugging Face Course: Transformer Models](https://huggingface.co/learn/nlp-course/chapter1/1)
- [nanoGPT](https://github.com/karpathy/nanoGPT) and [minGPT](https://github.com/karpathy/minGPT) by Andrej Karpathy (small GPT implementations in PyTorch)

---

## Questions?

Ask on our course Discord, come to office hours, or send me an email. If your model isn't learning and you can't figure out why, please don't wait until the last day to reach out!
