"""
Yelp Review Sentiment Analyzer
Analyzes customer reviews and predicts star ratings (1-5) based on sentiment.
"""

import json
import re
import pandas as pd
from textblob import TextBlob
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class YelpSentimentAnalyzer:
    """Analyzes Yelp reviews and predicts star ratings based on sentiment."""
    
    def __init__(self):
        # Positive and negative word lists for enhanced analysis
        self.strong_positive_words = [
            'amazing', 'excellent', 'fantastic', 'outstanding', 'perfect',
            'incredible', 'wonderful', 'exceptional', 'superb', 'delicious',
            'love', 'loved', 'best', 'awesome', 'phenomenal', 'heavenly'
        ]
        self.positive_words = [
            'good', 'great', 'nice', 'friendly', 'tasty', 'fresh', 'clean',
            'helpful', 'pleasant', 'satisfied', 'recommend', 'enjoy', 'enjoyed'
        ]
        self.negative_words = [
            'bad', 'poor', 'slow', 'cold', 'rude', 'dirty', 'disappointing',
            'mediocre', 'overpriced', 'underwhelming', 'bland', 'stale'
        ]
        self.strong_negative_words = [
            'terrible', 'horrible', 'worst', 'awful', 'disgusting', 'never',
            'hate', 'hated', 'nightmare', 'unacceptable', 'inedible', 'avoid'
        ]
    
    def count_sentiment_words(self, text):
        """Count positive and negative sentiment words in the text."""
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        
        strong_pos = sum(1 for w in words if w in self.strong_positive_words)
        pos = sum(1 for w in words if w in self.positive_words)
        neg = sum(1 for w in words if w in self.negative_words)
        strong_neg = sum(1 for w in words if w in self.strong_negative_words)
        
        return {
            'strong_positive': strong_pos,
            'positive': pos,
            'negative': neg,
            'strong_negative': strong_neg
        }
    
    def analyze_review(self, review_text):
        """
        Analyze a single review and predict star rating.
        
        Args:
            review_text: The review text to analyze
            
        Returns:
            dict with predicted_stars and explanation
        """
        # Get TextBlob sentiment
        blob = TextBlob(review_text)
        polarity = blob.sentiment.polarity  # -1 to 1
        subjectivity = blob.sentiment.subjectivity  # 0 to 1
        
        # Count sentiment words
        word_counts = self.count_sentiment_words(review_text)
        
        # Calculate weighted sentiment score
        word_score = (
            word_counts['strong_positive'] * 2 +
            word_counts['positive'] * 1 -
            word_counts['negative'] * 1 -
            word_counts['strong_negative'] * 2
        )
        
        # Normalize word score
        total_sentiment_words = sum(word_counts.values())
        if total_sentiment_words > 0:
            normalized_word_score = word_score / (total_sentiment_words * 2)
        else:
            normalized_word_score = 0
        
        # Combine polarity and word-based scores
        combined_score = (polarity * 0.6) + (normalized_word_score * 0.4)
        
        # Check for strong indicators
        has_strong_positive = word_counts['strong_positive'] >= 2
        has_strong_negative = word_counts['strong_negative'] >= 2
        
        # Determine star rating
        if has_strong_negative and combined_score < -0.2:
            predicted_stars = 1
            sentiment_label = "extremely negative"
        elif combined_score < -0.3:
            predicted_stars = 1
            sentiment_label = "very negative"
        elif combined_score < -0.1:
            predicted_stars = 2
            sentiment_label = "mostly negative"
        elif combined_score < 0.1:
            predicted_stars = 3
            sentiment_label = "mixed/neutral"
        elif combined_score < 0.3:
            predicted_stars = 4
            sentiment_label = "mostly positive"
        elif has_strong_positive and combined_score >= 0.3:
            predicted_stars = 5
            sentiment_label = "extremely positive"
        else:
            predicted_stars = 4
            sentiment_label = "positive"
        
        # Generate explanation
        explanation_parts = [f"Overall sentiment is {sentiment_label} (score: {combined_score:.2f})."]
        
        if word_counts['strong_positive'] > 0:
            explanation_parts.append(f"Contains {word_counts['strong_positive']} strongly positive expressions.")
        if word_counts['strong_negative'] > 0:
            explanation_parts.append(f"Contains {word_counts['strong_negative']} strongly negative expressions.")
        if word_counts['positive'] > word_counts['negative']:
            explanation_parts.append("More positive than negative language used.")
        elif word_counts['negative'] > word_counts['positive']:
            explanation_parts.append("More negative than positive language used.")
        
        explanation = " ".join(explanation_parts)
        
        return {
            "predicted_stars": predicted_stars,
            "explanation": explanation
        }
    
    def analyze_single_review(self, review_text):
        """Analyze a single review and return JSON result."""
        result = self.analyze_review(review_text)
        return json.dumps(result, indent=2)


def load_yelp_dataset(file_path, sample_size=None):
    """
    Load Yelp reviews dataset from CSV file.
    
    Args:
        file_path: Path to the yelp.csv file
        sample_size: Number of samples to use (None for all)
        
    Returns:
        DataFrame with reviews
    """
    print(f"Loading dataset from {file_path}...")
    df = pd.read_csv(file_path)
    
    print(f"Dataset loaded with {len(df)} reviews")
    print(f"Columns: {df.columns.tolist()}")
    
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
        print(f"Sampled {sample_size} reviews for analysis")
    
    return df


def evaluate_predictions(df, analyzer):
    """
    Evaluate the analyzer's predictions against actual star ratings.
    
    Args:
        df: DataFrame with 'text' and 'stars' columns
        analyzer: YelpSentimentAnalyzer instance
        
    Returns:
        DataFrame with predictions and evaluation metrics
    """
    predictions = []
    
    print("\nAnalyzing reviews...")
    for idx, row in df.iterrows():
        result = analyzer.analyze_review(row['text'])
        predictions.append({
            'actual_stars': row['stars'],
            'predicted_stars': result['predicted_stars'],
            'explanation': result['explanation'],
            'text_preview': row['text'][:100] + '...' if len(row['text']) > 100 else row['text']
        })
    
    results_df = pd.DataFrame(predictions)
    
    # Calculate accuracy metrics
    exact_match = (results_df['actual_stars'] == results_df['predicted_stars']).mean()
    within_one = (abs(results_df['actual_stars'] - results_df['predicted_stars']) <= 1).mean()
    
    print(f"\n{'='*60}")
    print("EVALUATION METRICS")
    print(f"{'='*60}")
    print(f"Exact Match Accuracy: {exact_match:.2%}")
    print(f"Within 1 Star Accuracy: {within_one:.2%}")
    
    # Confusion-style breakdown
    print(f"\n{'='*60}")
    print("PREDICTION BREAKDOWN BY ACTUAL STARS")
    print(f"{'='*60}")
    for star in range(1, 6):
        subset = results_df[results_df['actual_stars'] == star]
        if len(subset) > 0:
            avg_pred = subset['predicted_stars'].mean()
            print(f"Actual {star} stars: Avg prediction = {avg_pred:.2f} (n={len(subset)})")
    
    return results_df


def main():
    """Main function to run the Yelp sentiment analyzer."""
    import os
    
    analyzer = YelpSentimentAnalyzer()
    
    # Check for dataset file
    dataset_path = "yelp.csv"
    
    if os.path.exists(dataset_path):
        # Load and analyze the dataset
        df = load_yelp_dataset(dataset_path, sample_size=500)
        
        # Evaluate predictions
        results_df = evaluate_predictions(df, analyzer)
        
        # Save results
        results_df.to_csv("prediction_results.csv", index=False)
        print(f"\nResults saved to prediction_results.csv")
        
        # Show sample predictions
        print(f"\n{'='*60}")
        print("SAMPLE PREDICTIONS")
        print(f"{'='*60}")
        for i, row in results_df.head(5).iterrows():
            print(f"\nReview: {row['text_preview']}")
            print(f"Actual: {row['actual_stars']} stars | Predicted: {row['predicted_stars']} stars")
            print(f"Explanation: {row['explanation']}")
            print("-" * 40)
    else:
        print("Dataset not found. Running demo with sample reviews...\n")
        
        # Demo with sample reviews
        sample_reviews = [
            "This place is absolutely amazing! The food was delicious and the service was exceptional. Best restaurant in town!",
            "Terrible experience. The food was cold, the waiter was rude, and I will never go back. Worst meal ever.",
            "It was okay. Nothing special but not bad either. Average food and service.",
            "Great food but the wait was too long. The staff was friendly though. Would recommend.",
            "Disappointing. The food was mediocre and overpriced. Expected much better based on reviews."
        ]
        
        print("DEMO: Analyzing sample reviews\n")
        print("=" * 60)
        
        for i, review in enumerate(sample_reviews, 1):
            print(f"\nReview {i}:")
            print(f'"{review}"')
            print("\nAnalysis:")
            result = analyzer.analyze_single_review(review)
            print(result)
            print("-" * 60)
    
    print("\n" + "=" * 60)
    print("To use with Yelp dataset:")
    print("1. Download from: https://www.kaggle.com/datasets/omkarsabnis/yelp-reviews-dataset")
    print("2. Place 'yelp.csv' in the same directory as this script")
    print("3. Run the script again")
    print("=" * 60)


if __name__ == "__main__":
    main()
