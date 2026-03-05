# PubMed Text Mining for Agricultural Research

A powerful Python-based tool for automated literature mining, semantic analysis, and visualization of scientific publications from PubMed.

## Overview
This project provides a comprehensive pipeline for researchers to extract, process, and analyze scientific literature. While it is configured for agricultural research (specifically crops like Maize, Bean, and Avocado), the modular architecture allows for easy adaptation to any research domain.

## Key Features
- **Automated PubMed Extraction:** Seamless integration with NCBI Entrez for searching and fetching articles by author, keyword, or date range.
- **Advanced Natural Language Processing (NLP):**
    - Text cleaning and normalization (NLTK).
    - Tokenization, lemmatization, and custom stopword removal.
    - Named Entity Recognition (NER).
- **Machine Learning & Statistical Analysis:**
    - **Vectorization:** TF-IDF and Count Vectorization for semantic representation.
    - **Clustering:** K-Means and DBSCAN for thematic grouping of publications.
    - **Dimensionality Reduction:** PCA and t-SNE for high-dimensional data visualization.
- **Network Analysis:** Semantic similarity graphs connecting related articles using `NetworkX`.
- **Rich Visualizations:**
    - Interactive similarity maps.
    - Publication frequency trends.
    - Word clouds and co-occurrence matrices.
    - Crop-specific mention analysis.

## Project Structure
- `TM_posdoc_pubmed.py`: The main execution script containing the full pipeline from search to visualization.

## Requirements
To run this tool, you will need:
- Python 3.x
- Libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`, `networkx`, `biopython`, `scikit-learn`, `nltk`, `wordcloud`.

## Configuration
Before running, ensure you set your email for the NCBI Entrez API:
```python
Entrez.email = "your.email@example.com"
```

## Usage
Simply run the main script to start the analysis:
```bash
python TM_posdoc_pubmed.py
```

## Authors
- **Leal-Mercado L.**
- **Gutiérrez-Miceli FA.**
