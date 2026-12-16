# Intelligent Framework for Legal Document Summarization and Clause Extraction

Final project for the Building AI course

## Summary

This project develops an intelligent NLP framework for analyzing lengthy Indian Supreme Court judgments. It combines Transformer based abstractive summarization and BERT based legal clause classification to generate concise summaries and identify important legal sections automatically.

## Background

Legal documents, particularly Indian Supreme Court judgments, often contain lengthy descriptions, complex legal terminology, arguments, facts, legal analysis, and judicial decisions. Understanding these documents requires considerable time and legal knowledge.

Manually reviewing lengthy legal documents can be challenging for legal researchers, students, and professionals who need to identify relevant information quickly.

This project aims to address the following problems:

- Lengthy legal judgments make information retrieval time consuming.
- Important legal information is distributed across different sections of a document.
- Manually identifying facts, arguments, analysis, and judgements requires significant effort.
- Conventional summarization methods may fail to preserve important legal context.
- There is a need for automated tools that can simplify legal document analysis.

The motivation behind this project is to explore how Artificial Intelligence and Natural Language Processing can improve access to legal information and make lengthy legal documents easier to understand.

## How is it used?

The framework is designed to assist users who need to analyze and understand lengthy legal documents, including law students, legal researchers, and individuals interested in legal case analysis.

The system consists of four major stages.

### 1. Document Input and Preprocessing

The user provides a legal document for analysis. The document undergoes preprocessing, including text cleaning, normalization, removal of unnecessary headers and footers, and segmentation into manageable text chunks.

### 2. Abstractive Legal Document Summarization

The preprocessed document is passed to a Transformer based summarization model.

Three models were implemented and evaluated:

- FLAN T5 Small
- T5 Small
- BART Base

T5 Small was selected as the final summarization model based on its computational efficiency and stable performance.

The model generates a concise summary while attempting to preserve the important information contained in the original judgment.

### 3. Legal Clause Classification

A BERT based classification model processes legal document segments and identifies their categories.

The classifier predicts five legal categories:

- Facts
- Argument
- Analysis
- Judgement
- Statute

This helps organize the document into meaningful sections and makes important legal information easier to identify.

### 4. Result Presentation

The summarization and classification outputs are presented through a graphical user interface developed using Streamlit and Flask based prototypes.

The framework demonstrates how automated summarization and clause classification can work together to support legal document analysis.

## Data sources and AI methods

### Data Sources

The project uses two Indian legal document datasets.

**IN Abs Dataset**

The IN Abs dataset contains Indian Supreme Court case documents and their corresponding abstractive summaries.

- Total documents available: 7130
- Training samples used: 7030
- Testing samples used: 100

This dataset was used to train and evaluate the abstractive summarization models.

**IN Ext Dataset**

The IN Ext dataset contains 50 Indian Supreme Court case documents with expert generated extractive summaries.

Each document includes summaries prepared by two legal experts, identified as A1 and A2.

The dataset contains full document and segment wise summaries covering the following categories:

- Analysis
- Argument
- Facts
- Judgement
- Statute

This dataset was used to support legal segment analysis and clause classification.

### AI and Machine Learning Methods

The project implements Transformer based Natural Language Processing techniques.

**Abstractive Summarization**

The following models were implemented and compared:

- Google FLAN T5 Small
- T5 Small
- Facebook BART Base

The models were fine tuned using the Hugging Face Transformers framework.

T5 Small was selected as the final summarization model.

**Legal Clause Classification**

A BERT based classification model was trained to classify legal document segments into five predefined categories.

The model achieved the following evaluation results:

- Accuracy: 86.32 percent
- F1 Score: 86.16 percent

**Evaluation Methods**

Summarization performance was evaluated using:

- ROUGE 1
- ROUGE 2
- ROUGE L

Classification performance was evaluated using accuracy and F1 score.

### Experimental Results

The following results were obtained during the summarization experiment using 3000 training samples and four epochs.

| Model | ROUGE 1 | ROUGE 2 | ROUGE L |
|---|---|---|---|
| FLAN T5 Small | 0.1066 | 0.0332 | 0.0875 |
| T5 Small | 0.1114 | 0.0404 | 0.0948 |
| BART Base | 0.1109 | 0.0421 | 0.0897 |

T5 Small achieved the highest ROUGE 1, ROUGE 2, and ROUGE L scores in this experiment and was selected for the final implementation.

### Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| NLP Framework | Hugging Face Transformers |
| Summarization Models | T5 Small, FLAN T5 Small, BART Base |
| Classification Model | BERT |
| Data Processing | Pandas, NumPy |
| Evaluation | ROUGE, Accuracy, F1 Score |
| Development Environment | Google Colab, Jupyter Notebook |
| User Interface | Streamlit, Flask, HTML, CSS |

## Challenges

Developing an intelligent framework for legal document analysis involves several technical and practical challenges.

**Long Document Processing**

Legal judgments can contain lengthy text that exceeds the maximum input token length supported by Transformer models. Document segmentation and chunking were used to address this limitation.

**Computational Limitations**

Fine tuning Transformer models requires considerable computational resources. GPU memory limitations and training time influenced model selection and experimentation.

**Domain Specific Language**

Legal documents contain specialized terminology and complex sentence structures. General purpose language models may not always capture legal context accurately.

**Summarization Quality**

Generating concise summaries while preserving important legal information is challenging. ROUGE metrics were used to compare model performance, although they do not fully measure legal correctness or factual consistency.

**Clause Classification**

Identifying the correct legal category requires understanding the context and structure of each document segment. The BERT classifier achieved an evaluation accuracy of 86.32 percent, indicating that classification errors remain possible.

**Ethical Considerations**

The framework is intended for academic research and assistance in legal document understanding. Its outputs should not replace professional legal interpretation or be treated as authoritative legal advice.

## What next?

The project can be extended through several improvements.

- Integration of domain specific language models such as Legal BERT and InLegalBERT.
- Experimentation with Legal T5 and other legal domain summarization models.
- Training on the complete IN Abs dataset.
- Improving long document summarization through hierarchical summarization techniques.
- Enhancing clause classification through better document segmentation and contextual representations.
- Adding side by side comparisons of multiple summarization models.
- Improving the graphical user interface and document visualization.
- Introducing additional evaluation metrics such as BLEU, Precision, Recall, and confusion matrices.
- Exploring retrieval augmented generation to support context based legal document analysis.

Further research and computational resources would help improve the accuracy, scalability, and practical usability of the framework.

## Acknowledgments

- Reaktor Innovations and the University of Helsinki for providing the Building AI course project template.
- The authors and contributors of the IN Abs and IN Ext legal document datasets.
- Hugging Face for providing the Transformers framework and pretrained language models.
- Google Colab for providing the computational environment used during model experimentation.
- The research work titled Legal Case Document Summarization: Extractive and Abstractive Methods and Their Evaluation by Abhay Shukla and co-authors, which provided the dataset foundation for this project.

## Author

Priom Dutta

Master of Computer Applications

Vellore Institute of Technology, Vellore

