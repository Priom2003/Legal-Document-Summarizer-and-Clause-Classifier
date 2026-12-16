# Intelligent Framework for Legal Document Summarization and Clause Extraction

## Overview

This project presents an NLP based framework for automated legal document analysis. It combines abstractive summarization and clause classification to simplify lengthy Indian Supreme Court judgments.

Legal documents are often lengthy and contain complex legal terminology. Manually understanding these documents can be time consuming.

This project aims to address this challenge using Transformer based Natural Language Processing models.

The framework focuses on two major tasks.

1. Abstractive Summarization

Generates concise summaries of lengthy legal documents while preserving important information.

2. Legal Clause Classification

Identifies and classifies legal text into five meaningful categories: Facts, Arguments, Analysis, Judgement, and Statutes.

## Key Features

- Automated summarization of Indian Supreme Court judgments.
- Implementation and comparison of multiple Transformer models.
- BERT based legal clause classification.
- Classification into five legal categories.
- Text preprocessing and document segmentation.
- Handling lengthy legal documents through text chunking.
- Evaluation using ROUGE metrics and classification metrics.
- Graphical user interface for document analysis.

## System Architecture

The framework consists of four major modules.

### 1. Data Loading and Preprocessing

- Loading legal case documents and reference summaries.
- Text cleaning and normalization.
- Removal of unnecessary headers, footers, and citation noise.
- Filtering irrelevant case metadata.
- Tokenization and segmentation of legal documents.
- Chunking long documents to handle Transformer input length limitations.

### 2. Abstractive Legal Document Summarization

Three Transformer based models were implemented and evaluated.

- FLAN T5 Small
- T5 Small
- BART Base

The models were fine tuned using the Hugging Face Transformers framework and evaluated using ROUGE metrics.

Final Model Selection: T5 Small

T5 Small was selected based on its computational efficiency and stable performance under the available hardware constraints.

### 3. Legal Clause Classification

A BERT based classification model was implemented to identify different structural segments of legal documents.

The classifier predicts five categories.

- Analysis
- Argument
- Facts
- Judgement
- Statute

The model was trained using labelled legal document segments.

### 4. Graphical User Interface

A prototype user interface was developed to demonstrate the framework functionality.

The interface supports the presentation of legal document analysis results, including summarization and clause classification.

## Datasets

This project uses two Indian legal document datasets.

### IN Abs Dataset

- Contains 7130 Indian Supreme Court case documents and their corresponding abstractive summaries.
- 7030 document summary pairs were sampled for training.
- The remaining 100 pairs were used for testing.
- Used for training and evaluating abstractive summarization models.

### IN Ext Dataset

- Contains 50 Indian Supreme Court case documents.
- Includes expert generated extractive summaries from two legal experts, A1 and A2.
- Provides full document and segment wise summaries.
- Includes Analysis, Argument, Facts, Judgement, and Statute categories.

Dataset Reference:

Shukla et al. Legal Case Document Summarization: Extractive and Abstractive Methods and Their Evaluation.

## Experimental Results

### Abstractive Summarization

The following results were obtained during the 3000 sample training experiment using four epochs.

Model: FLAN T5 Small

ROUGE 1: 0.1066

ROUGE 2: 0.0332

ROUGE L: 0.0875

Model: T5 Small

ROUGE 1: 0.1114

ROUGE 2: 0.0404

ROUGE L: 0.0948

Model: BART Base

ROUGE 1: 0.1109

ROUGE 2: 0.0421

ROUGE L: 0.0897

Observation:

T5 Small achieved the highest ROUGE 1, ROUGE 2, and ROUGE L scores among the three models in this experiment.

### Clause Classification

The BERT based clause classifier achieved the following evaluation results.

Evaluation Accuracy: 86.32 percent

Evaluation F1 Score: 86.16 percent

These results demonstrate the model ability to identify different structural components of legal documents.

## Technology Stack

Programming Language: Python

Deep Learning: PyTorch

NLP Framework: Hugging Face Transformers

Models: T5 Small, FLAN T5 Small, BART Base, BERT

Data Processing: Pandas, NumPy

Evaluation: ROUGE, Accuracy, F1 Score

Development Environment: Google Colab, Jupyter Notebook

Interface: Streamlit, Flask, HTML, CSS

## Project Workflow

1. Load the IN Abs and IN Ext datasets.
2. Preprocess and normalize the legal documents.
3. Tokenize and prepare documents for Transformer models.
4. Fine tune summarization models using document summary pairs.
5. Compare summarization performance using ROUGE metrics.
6. Train the BERT based clause classification model.
7. Predict legal clause categories for document segments.
8. Integrate the models into a graphical user interface.
9. Generate and display summarization and classification results.

## Installation and Setup

### Prerequisites

- Python 3.9 or later
- Google Colab or Jupyter Notebook
- GPU acceleration recommended for model training

### Install Dependencies

pip install torch transformers datasets

pip install accelerate evaluate rouge-score

pip install pandas numpy nltk streamlit flask

### Running the Project

1. Clone the repository from GitHub.

git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git

2. Navigate to the project directory.

cd YOUR_REPOSITORY

3. Install the required dependencies.

4. Download and prepare the IN Abs and IN Ext datasets.

5. Open the relevant notebooks in Google Colab or Jupyter Notebook.

6. Execute the preprocessing, model training, and evaluation notebooks.

7. Load the trained model checkpoints to perform summarization and clause classification through the application interface.

Note: Update the execution commands according to the actual notebook names, model checkpoint locations, and application entry point in the repository.

## Hardware Considerations

Model training and experimentation were conducted primarily using Google Colab GPU environments.

The project involved computational constraints associated with:

- Long legal document sequences.
- Transformer model memory requirements.
- GPU memory limitations.
- Fine tuning time for larger models.

T5 Small was selected as the final summarization model partly because of its computational efficiency.

## Future Enhancements

- Integration of domain specific models such as Legal BERT and InLegalBERT.
- Experimentation with larger legal domain summarization models.
- Training on the complete IN Abs dataset.
- Improved long document handling and hierarchical summarization.
- Enhanced clause extraction and segment visualization.
- Side by side comparison of different summarization models.
- More comprehensive evaluation using ROUGE, BLEU, Precision, Recall, and F1 Score.
- Further improvements to the interactive document analysis interface.

## Research Objective

The primary objective of this project is to develop an intelligent NLP framework that assists in understanding lengthy legal documents by combining automated summarization with structured clause classification.

By integrating these capabilities, the framework aims to reduce manual effort and make legal information more accessible.

## Author

Priom Dutta

Master of Computer Applications

Vellore Institute of Technology, Vellore

## Disclaimer

This project is developed for academic and research purposes. Generated summaries and clause classifications should not be treated as substitutes for professional legal interpretation or legal advice.
