# Agent Guidelines for Thesis LLM Comparison Project

This document provides coding agents with essential information about build commands, code style, and conventions for this sentiment analysis research project.

## Project Overview

**Purpose**: Compare LLM-based sentiment analysis (Ollama) vs traditional ML (SVM + TF-IDF) on Amazon Food Reviews  
**Tech Stack**: Python 3.11, Jupyter notebooks, Ollama (llama3.2), scikit-learn, pandas  
**Dataset**: 568K Amazon Food Reviews → 5K train, 250 test (balanced positive/neutral/negative)

## File Structure

```
.
├── Reviews.csv                          # Original dataset (568K reviews)
├── train.csv                           # 5K balanced samples for SVM training
├── test.csv                            # 250 balanced samples for evaluation
├── create_dataset_split.py             # Dataset preparation script
├── dataset_analysis.ipynb              # Data visualization notebook
├── ollama_zeroshot_sentiment.ipynb     # Zero-shot LLM approach
├── ollama_fewshot_sentiment.ipynb      # Few-shot LLM approach
└── AGENTS.md                           # This file
```

## Running Code

### Python Scripts
```bash
# Run dataset preparation
python create_dataset_split.py

# Execute from command line (if needed)
python -m jupyter nbconvert --to notebook --execute <notebook>.ipynb
```

### Jupyter Notebooks
```bash
# Start Jupyter
jupyter notebook

# Or use JupyterLab
jupyter lab

# Run specific notebook from CLI
jupyter nbconvert --execute --to notebook --inplace ollama_zeroshot_sentiment.ipynb
```

### Ollama Operations
```bash
# Check Ollama status
ollama list

# Pull a model
ollama pull llama3.2

# Test model manually
ollama run llama3.2 "Classify sentiment: This is great!"
```

### Testing
This is a research project with no formal test suite. Validation is done through:
- Jupyter notebook cell execution
- Confusion matrix analysis
- Accuracy/precision/recall metrics from sklearn

## Code Style Guidelines

### Python Scripts

#### Imports
```python
# Standard library first
import time
import warnings

# Third-party packages
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report

# Local imports last (if any)
```

#### Formatting
- **Line length**: ~80 chars for readability (flexible for data science)
- **Indentation**: 4 spaces (no tabs)
- **String quotes**: Single quotes `'text'` preferred, double for docstrings
- **Docstrings**: Use triple double-quotes with clear parameter descriptions

#### Function Style
```python
def classify_sentiment_zeroshot(review_text, model='llama3.2'):
    """
    Classify sentiment using Ollama with zero-shot learning.
    
    Args:
        review_text (str): The review to classify
        model (str): Ollama model name (default: llama3.2)
        
    Returns:
        str: Predicted sentiment (positive/neutral/negative)
    """
    # Implementation here
    pass
```

#### Naming Conventions
- **Functions/variables**: `snake_case` (e.g., `create_prompt_fewshot`, `test_df`)
- **Constants**: `UPPER_SNAKE_CASE` (e.g., `SAMPLE_SIZE = 250`)
- **Classes**: `PascalCase` (rare in this project)
- **File names**: `snake_case.py` or descriptive notebooks

#### Print Statements
Use clear, formatted output with visual separators:
```python
print("=" * 80)
print("SECTION TITLE")
print("=" * 80)
print(f"✓ Success message with checkmark")
print(f"⚠ Warning message")
print(f"✗ Error message")
```

### Jupyter Notebooks

#### Cell Organization
1. **Markdown header** explaining section purpose
2. **Code execution** with clear comments
3. **Output display** with formatted prints
4. **Visualizations** where appropriate

#### Magic Commands
```python
# Suppress warnings
warnings.filterwarnings('ignore')

# Set matplotlib inline (implicit in notebooks)
%matplotlib inline
```

#### Visualization Style
```python
# Consistent styling across notebooks
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
```

## Error Handling

### Script Errors
```python
try:
    result = some_operation()
except Exception as e:
    print(f"✗ Error: {e}")
    return 'neutral'  # Safe fallback for sentiment
```

### Ollama-Specific
```python
try:
    response = ollama.generate(model='llama3.2', prompt=prompt)
    prediction = response['response'].strip().lower()
    
    # Validate response
    if prediction not in ['positive', 'neutral', 'negative']:
        print(f"⚠ Unexpected response: '{prediction}' - defaulting to 'neutral'")
        return 'neutral'
        
    return prediction
except Exception as e:
    print(f"✗ Ollama error: {e}")
    return 'neutral'
```

## Data Science Conventions

### DataFrame Operations
```python
# Load with explicit encoding if needed
df = pd.read_csv('file.csv')

# Column selection - keep essential only
df = df[['Text', 'Score', 'sentiment']]

# Reset index after operations
df = df.reset_index(drop=True)
```

### Metrics Reporting
Always report multiple metrics, not just accuracy:
```python
from sklearn.metrics import classification_report, confusion_matrix

# Detailed report
print(classification_report(y_true, y_pred, digits=4))

# Confusion matrix with visualization
cm = confusion_matrix(y_true, y_pred, labels=['positive', 'neutral', 'negative'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
```

### Reproducibility
Always set random seeds:
```python
# For train/test split
train_test_split(..., random_state=42)

# For sampling
df.sample(n=100, random_state=42)

# For Ollama (deterministic)
ollama.generate(model='llama3.2', prompt=prompt, options={'temperature': 0})
```

## Prompt Engineering Guidelines

### Structure
1. **Task description** (clear, concise)
2. **Category definitions** (with examples or star ratings)
3. **Examples** (for few-shot only - ensure quality!)
4. **Input format**
5. **Output format** (always specify: "Output ONLY one word...")

### Zero-Shot Template
```python
prompt = f"""Classify the overall sentiment of this product review.

Sentiment categories:
- positive: reviewer is satisfied (like giving 4 or 5 stars)
- negative: reviewer is dissatisfied (like giving 1 or 2 stars)
- neutral: mixed feelings (like giving 3 stars)

Output ONLY one word (lowercase): positive, negative, or neutral

Review: {review_text}

Sentiment:"""
```

### Few-Shot Requirements
- Use 2-3 **clear, unambiguous** examples per class
- Verify examples match labels (incorrect examples cause confusion!)
- Keep examples short (~20-30 words)
- Use real review style from the dataset

## Git Commit Style (If Using Version Control)

```
feat: add few-shot learning notebook with 6 examples
fix: correct neutral examples that were actually negative
refactor: improve prompt structure with star rating guidance
docs: update AGENTS.md with prompt engineering guidelines
data: create balanced train/test split (5K/250)
```

## Performance Expectations

- **Zero-shot baseline**: 73.6% accuracy (llama3.2 3B)
- **Few-shot target**: 78-82% accuracy (with good examples)
- **Processing speed**: ~2-3 seconds per review
- **Batch processing**: ~10-15 minutes for 250 reviews

## Common Pitfalls to Avoid

1. **Bad few-shot examples**: Always verify sentiment labels match content
2. **Temperature settings**: Use `temperature=0` for reproducibility in thesis work
3. **Unbalanced datasets**: Always check class distribution
4. **Missing validation**: Log unexpected model outputs
5. **Hardcoded paths**: Use relative paths for portability

---

**Note for Agents**: This is a thesis research project comparing ML approaches. Maintain scientific rigor: document decisions, ensure reproducibility, and validate all results with multiple metrics.
