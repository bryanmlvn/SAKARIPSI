#!/usr/bin/env python3
"""
Create balanced train/test split from Reviews.csv
- Train: 5000 samples (balanced across sentiment classes)
- Test: 250 samples (balanced across sentiment classes)
- Output: train.csv and test.csv
"""

import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

print("=" * 60)
print("Creating Balanced Train/Test Split")
print("=" * 60)

# Load the dataset
print("\n[1/6] Loading Reviews.csv...")
df = pd.read_csv('Reviews.csv')
print(f"   ✓ Loaded {len(df):,} reviews")

# Create sentiment labels from Score
print("\n[2/6] Creating sentiment labels from Score...")
df['sentiment'] = df['Score'].map({
    1: 'negative',
    2: 'negative',
    3: 'neutral',
    4: 'positive',
    5: 'positive'
})

# Check original distribution
print(f"\n   Original sentiment distribution:")
print(df['sentiment'].value_counts())
print(f"\n   Percentage distribution:")
print(df['sentiment'].value_counts(normalize=True) * 100)

# Balance the dataset by sampling equally from each class
print("\n[3/6] Balancing classes...")
total_samples = 5000 + 250  # 5250 total needed
samples_per_class = total_samples // 3  # 1750 per class

balanced_dfs = []
for sentiment in ['positive', 'neutral', 'negative']:
    sentiment_df = df[df['sentiment'] == sentiment]
    
    if len(sentiment_df) >= samples_per_class:
        # Enough samples available
        sampled = sentiment_df.sample(n=samples_per_class, random_state=42)
        balanced_dfs.append(sampled)
        print(f"   ✓ {sentiment:8s}: sampled {samples_per_class:,} from {len(sentiment_df):,} available")
    else:
        # Not enough samples - use all available
        balanced_dfs.append(sentiment_df)
        print(f"   ⚠ {sentiment:8s}: only {len(sentiment_df):,} available (need {samples_per_class:,})")

# Combine balanced samples
balanced_df = pd.concat(balanced_dfs, ignore_index=True)
print(f"\n   Total balanced samples: {len(balanced_df):,}")

# Verify balance
print(f"\n   Balanced distribution:")
print(balanced_df['sentiment'].value_counts())

# Split into train (5000) and test (250)
print("\n[4/6] Splitting into train and test sets...")
train_df, test_df = train_test_split(
    balanced_df,
    test_size=250,
    train_size=5000,
    stratify=balanced_df['sentiment'],  # Maintain balance in both sets
    random_state=42  # Reproducible split
)

print(f"   ✓ Train set: {len(train_df):,} samples")
print(f"   ✓ Test set:  {len(test_df):,} samples")

# Verify distributions
print(f"\n   Train set distribution:")
print(train_df['sentiment'].value_counts().sort_index())
print(f"\n   Test set distribution:")
print(test_df['sentiment'].value_counts().sort_index())

# Select only essential columns
print("\n[5/6] Selecting columns: Text, Score, sentiment...")
train_df = train_df[['Text', 'Score', 'sentiment']].reset_index(drop=True)
test_df = test_df[['Text', 'Score', 'sentiment']].reset_index(drop=True)

# Save to CSV files
print("\n[6/6] Saving files...")
train_df.to_csv('train.csv', index=False)
test_df.to_csv('test.csv', index=False)

print(f"   ✓ Saved: train.csv ({len(train_df):,} rows)")
print(f"   ✓ Saved: test.csv ({len(test_df):,} rows)")

# Summary statistics
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"\nTrain set:")
print(f"  • Total samples: {len(train_df):,}")
print(f"  • Positive:  {len(train_df[train_df['sentiment']=='positive']):,} ({len(train_df[train_df['sentiment']=='positive'])/len(train_df)*100:.1f}%)")
print(f"  • Neutral:   {len(train_df[train_df['sentiment']=='neutral']):,} ({len(train_df[train_df['sentiment']=='neutral'])/len(train_df)*100:.1f}%)")
print(f"  • Negative:  {len(train_df[train_df['sentiment']=='negative']):,} ({len(train_df[train_df['sentiment']=='negative'])/len(train_df)*100:.1f}%)")

print(f"\nTest set:")
print(f"  • Total samples: {len(test_df):,}")
print(f"  • Positive:  {len(test_df[test_df['sentiment']=='positive']):,} ({len(test_df[test_df['sentiment']=='positive'])/len(test_df)*100:.1f}%)")
print(f"  • Neutral:   {len(test_df[test_df['sentiment']=='neutral']):,} ({len(test_df[test_df['sentiment']=='neutral'])/len(test_df)*100:.1f}%)")
print(f"  • Negative:  {len(test_df[test_df['sentiment']=='negative']):,} ({len(test_df[test_df['sentiment']=='negative'])/len(test_df)*100:.1f}%)")

# Show sample reviews
print("\n" + "=" * 60)
print("SAMPLE REVIEWS FROM TEST SET")
print("=" * 60)
for sentiment in ['positive', 'neutral', 'negative']:
    sample = test_df[test_df['sentiment'] == sentiment].iloc[0]
    print(f"\n{sentiment.upper()} (Score: {sample['Score']}):")
    print(f"  {sample['Text'][:150]}...")

print("\n" + "=" * 60)
print("✓ Dataset split completed successfully!")
print("=" * 60)
