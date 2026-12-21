# AI-Powered Customer Support Intelligence

## Project Overview

AI-Powered Customer Support Intelligence is a data science project that analyzes customer support tickets using Python, Natural Language Processing (NLP), Machine Learning, and data visualization.

The project explores customer sentiment, ticket categorization, priority prediction, recurring customer issues, and automated response suggestions. It also provides an interactive Streamlit application for exploring tickets and reviewing suggested responses.

## Project Objectives

- Analyze customer support ticket data.
- Clean and preprocess unstructured text.
- Perform sentiment analysis.
- Explore ticket classification using Machine Learning.
- Predict ticket priority and evaluate model performance.
- Discover recurring customer issues through clustering.
- Generate predefined response suggestions.
- Build an interactive Power BI dashboard.
- Develop a Streamlit application for ticket analysis and response review.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib |
| NLP | NLTK, Scikit-learn |
| Transformer NLP | Hugging Face Transformers |
| Semantic Embeddings | Sentence Transformers |
| Machine Learning | Logistic Regression, Linear SVC, Multinomial Naive Bayes, K-Means |
| Dashboard | Microsoft Power BI |
| Web Application | Streamlit |
| Development Tools | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## Project Structure

```text
ai_customer_support/
│
├── data/
│   ├── raw/
│   │   └── customer_support_tickets.csv
│   │
│   └── processed/
│       ├── cleaned_customer_support.csv
│       ├── nlp_processed_customer_support.csv
│       ├── customer_support_with_sentiment.csv
│       ├── customer_support_with_clusters.csv
│       ├── customer_support_semantic_clusters.csv
│       ├── customer_support_with_response_suggestions.csv
│       └── model evaluation and analysis files
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_text_preprocessing.ipynb
│   ├── 04_sentiment_analysis.ipynb
│   ├── 05_transformer_sentiment_analysis.ipynb
│   ├── 06_advanced_ticket_classification.ipynb
│   └── 07_ai_response_suggestions.ipynb
│
├── models/
│
├── visualizations/
│
├── dashboard/
│   └── Customer_Support_Dashboard.pbix
│
├── app/
│   └── app.py
│
├── README.md
└── run_project.bat
```

## Project Workflow

### 1. Data Understanding and Cleaning

- Explored the customer support dataset.
- Analyzed dataset dimensions, columns, missing values, and duplicates.
- Removed personally identifiable customer information.
- Standardized column names.
- Removed duplicate ticket records.

### 2. Text Preprocessing

- Combined ticket subjects and descriptions.
- Converted text to lowercase.
- Removed unnecessary placeholders, URLs, email addresses, and punctuation.
- Applied stop-word removal while preserving important negations.
- Generated processed text for NLP experiments.
- Applied TF-IDF vectorization and exploratory clustering.

### 3. Sentiment Analysis

Implemented two approaches:

- VADER sentiment analysis for positive, negative, and neutral classification.
- DistilBERT transformer-based sentiment analysis for experimental comparison.

### 4. Machine Learning – Ticket Classification

Experimented with:

- Logistic Regression
- Linear Support Vector Classification
- Multinomial Naive Bayes

Used TF-IDF features and evaluated classification performance using accuracy and macro F1-score.

### 5. Priority Prediction

Explored Machine Learning models to predict ticket priority using ticket text.

Compared multiple classification algorithms and evaluated their performance against a majority-class baseline.

### 6. Customer Issue Clustering

Used Sentence Transformers to generate semantic text embeddings.

Applied K-Means clustering to explore recurring customer support themes and evaluated different cluster counts using silhouette scores.

### 7. AI-Assisted Response Suggestions

Developed a rule-based response suggestion system that:

- Identifies possible customer issue categories using keywords.
- Selects predefined response templates.
- Flags uncertain tickets for human review.
- Allows support agents to edit and approve suggested responses.

### 8. Power BI Dashboard

Created an interactive dashboard containing:

- Total ticket count
- Average customer age
- Distinct products
- Average customer satisfaction
- Ticket type distribution
- Ticket priority distribution
- Ticket status distribution
- Product-wise ticket analysis
- Interactive filters

### 9. Streamlit Application

Developed an interactive application with four main sections:

**Ticket Analytics**
- Visualizes ticket type, priority, status, and cluster distributions.

**Ticket Explorer**
- Searches tickets using ticket ID, subject, or description.
- Displays individual ticket details.

**NLP Insights**
- Displays sentiment distribution and processed text insights.

**Response Assistant**
- Searches and selects customer tickets.
- Displays detected issue categories and suggested responses.
- Allows response editing and human approval.
- Exports approved responses as CSV.

## Model Evaluation and Findings

The experiments revealed important limitations in the dataset.

- Ticket classification models did not meaningfully outperform the majority-class baseline.
- Priority prediction models also showed limited predictive performance.
- Transformer sentiment predictions differed substantially from VADER predictions.
- Semantic clustering showed weak cluster separation.
- Several ticket descriptions contained unrelated or mismatched information.

These findings demonstrate the importance of data quality and reliable evaluation when developing machine learning solutions.

## Dataset Limitations

The dataset contains noisy descriptions, unrelated text fragments, placeholder values, and inconsistencies between ticket subjects and descriptions.

Some fields also contain substantial missing values.

Consequently, model predictions are experimental and should not be treated as fully reliable business decisions.

The response suggestion system requires human review before a response is approved.

## Installation and Execution

### Prerequisites

- Python 3.13
- Jupyter Notebook
- Microsoft Power BI Desktop
- Required Python libraries

### Install dependencies

```bash
pip install pandas numpy matplotlib scikit-learn nltk spacy transformers sentence-transformers streamlit torch
```

### Run the Streamlit application

From the project root directory:

```bash
python -m streamlit run app/app.py
```

Alternatively, execute `run_project.bat` on Windows.

The application opens locally in your browser, usually at:

```text
http://localhost:8501
```

## Limitations and Future Improvements

- Improve dataset quality using better-validated customer support data.
- Create a manually labelled evaluation dataset.
- Improve sentiment and ticket classification performance.
- Explore more reliable issue detection methods.
- Develop context-aware response generation.
- Add persistent storage for approved responses.
- Improve deployment and application accessibility.

## Conclusion

This project demonstrates an end-to-end customer support analytics workflow combining data preprocessing, NLP, Machine Learning experiments, semantic clustering, Power BI reporting, and Streamlit application development.

It also highlights practical challenges such as noisy datasets, inconsistent labels, model evaluation, and the importance of human oversight in automated support systems.
