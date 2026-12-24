# Starbucks Drink Calorie Classifier - Decision Tree

Assignment 1 | MS Artificial Intelligence - Superior University Lahore

End-to-end ML pipeline to classify Starbucks beverages by calorie category using a Decision Tree Classifier.

## Model Results

| Split | Records | Accuracy |
|-------|---------|----------|
| Training (70%) | 169 | 98.82% |
| Validation (10%) | 25 | 84.00% |
| Test (20%) | 48 | 91.67% |

Best depth sweep (1-15): d=1 gives 92.0% validation accuracy

Top features:
1. Cholesterol (mg) - 0.6285
2. Total Carbohydrates (g) - 0.1273
3. Trans Fat (g) - 0.1152

## Calorie Categories

- Low: < 150 kcal
- Medium: 150-350 kcal
- High: > 350 kcal

## Project Structure

starbucks-decision-tree/
- data/ (3 CSV files)
- notebooks/ (Jupyter notebook with outputs)
- src/starbucks_decision_tree.py (main script)
- requirements.txt

## Quick Start

git clone https://github.com/Ahmad-AI-Engineer/starbucks-decision-tree.git
pip install -r requirements.txt
python src/starbucks_decision_tree.py

## Author
Muhammad Ahmad | AI Engineer | MS AI - Superior University Lahore
GitHub: https://github.com/Ahmad-AI-Engineer
Kaggle: https://kaggle.com/ahmadaiengineer
