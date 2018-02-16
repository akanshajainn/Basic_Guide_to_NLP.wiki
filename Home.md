Welcome to the Basic_Guide_to_NLP wiki!
Table of Contents
1. Introduction to NLP
2. Text Preprocessing
    * Noise Removal
    * Lexicon Normalization
        * Lemmatization
        * Stemming
    * Object Standardization
3. Text to Features (Feature Engineering on text data)
    * Syntactical Parsing
        * Dependency Grammar
        * Part of Speech Tagging
    * Entity Parsing
        * Phrase Detection
        * Named Entity Recognition
        * Topic Modelling
        * N-Grams
    * Statistical features
        * TF – IDF
        * Frequency / Density Features
        * Readability Features
    * Word Embeddings
4. Important tasks of NLP
    * Text Classification
    * Text Matching
        * Levenshtein Distance
        * Phonetic Matching
        * Flexible String Matching
    * Coreference Resolution
    * Other Problems
5. Important NLP libraries
______________________________________________________________________________________

1. NLP

NLP is a branch of data science that consists of systematic processes for analyzing, understanding, and deriving information from the text data in a smart and efficient manner. By utilizing NLP and its components, one can organize the massive chunks of text data, perform numerous automated tasks and solve a wide range of problems such as – automatic summarization, machine translation, named entity recognition, relationship extraction, sentiment analysis, speech recognition, and topic segmentation etc.
______________________________________________________________________________________

2. Text Preprocessing:

* Noise Removal
* Lexicon Normalization
* Object Standardization
￼
2.1 Noise Removal
A general approach for noise removal is to prepare a dictionary of noisy entities, and iterate the text object by tokens (or by words), eliminating those tokens which are present in the noise dictionary.

2.2 Lexicon Normalisation
Normalization is a pivotal step for feature engineering with text as it converts the high dimensional features (N different features) to the low dimensional space (1 feature), which is an ideal ask for any ML model.
* Stemming:  Stemming is a rudimentary rule-based process of stripping the suffixes (“ing”, “ly”, “es”, “s” etc) from a word.
* Lemmatization: Lemmatization, on the other hand, is an organized & step by step procedure of obtaining the root form of the word, it makes use of vocabulary (dictionary importance of words) and morphological analysis (word structure and grammar relations).

2.3 Object Standardization
Text data often contains words or phrases which are not present in any standard lexical dictionaries. These pieces are not recognized by search engines and models.
Some of the examples are – acronyms, hashtags with attached words, and colloquial slangs. With the help of regular expressions and manually prepared data dictionaries, this type of noise can be fixed, the code below uses a dictionary lookup method to replace social media slangs from a text.
______________________________________________________________________________________

3. Text to Features (Feature Engineering on text data)

To analyse a preprocessed data, it needs to be converted into features. Depending upon the usage, text features can be constructed using assorted techniques – Syntactical Parsing, Entities / N-grams / word-based features, Statistical features, and word embeddings. Read on to understand these techniques in detail.

3.1 Syntactic Parsing
analysis of words in the sentence for grammar and their arrangement in a manner that shows the relationships among the words. Dependency Grammar and Part of Speech tags are the important attributes of text syntactics.
* Dependency Trees – Sentences are composed of some words sewed together. The relationship among the words in a sentence is determined by the basic dependency grammar. Dependency grammar is a class of syntactic text analysis that deals with (labeled) asymmetrical binary relations between two lexical items (words). Every relation can be represented in the form of a triplet (relation, governor, dependent). 
* Part of speech tagging – Apart from the grammar relations, every word in a sentence is also associated with a part of speech (pos) tag (nouns, verbs, adjectives, adverbs etc). The pos tags defines the usage and function of a word in the sentence. 
		A.Word sense disambiguation: Some language words have multiple meanings according to their usage. For example, in the two sentences below:
		I. “Please book my flight for Delhi”
		II. “I am going to read this book in the flight”
		“Book” is used with different context, however the part of speech tag for both of the cases are different. In sentence I, the word “book” is 	used as  verb, while in II it is used as no un. (Lesk Algorithm            		is also us ed for similar purposes)

		B.Improving word-based features: A learning model could learn different contexts of a word when used word as the features, however if the part of speech tag is linked with them, the context is 			preserved, thus making 	strong features. For example:
		Sentence -“book my flight, I will read this book”
		Tokens – (“book”, 2), (“my”, 1), (“flight”, 1), (“I”, 1), (“will”, 1), (“read”, 1), (“this”, 1)
		Tokens with POS – (“book_VB”, 1), (“my_PRP$”, 1), (“flight_NN”, 1), (“I_PRP”, 1), (“will_MD”, 1), (“read_VB”, 1), (“this_DT”, 1), (“book_NN”, 1)

		C. Normalisation and Lemmatisation: POS tags are the basis of lemmatisation process for converting a word to its base form 	(lemma).

		D.Efficient stopword removal : P OS tags are also useful in efficient removal of stopwords.
		For example, there are some tags which always define the low 	frequency / less important words of a language. For example: (IN – “within”, “upon”, “except”), (CD – “one”,”two”, “hundred”), (MD – 			“may”, “mu st” etc)

3.2 Entity Extraction (Entities as features)
Entities are defined as the most important chunks of a sentence – noun phrases, verb phrases or both. Entity Detection algorithms are generally ensemble models of rule based parsing, dictionary lookups, pos tagging and dependency parsing.

A. Named Entity Recognition (NER).

A typical NER model consists of three blocks:
Noun phrase identification: This step deals with extracting all the noun phrases from a text using dependency parsing and part of speech tagging.
Phrase classification: This is the classification step in which all the extracted noun phrases are classified into respective categories (locations, names etc). Google Maps API provides a good path to disambiguate locations, Then, the open databases from dbpedia, wikipedia can be used to identify person names or company names. Apart from this, one can curate the lookup tables and dictionaries by combining information from different sources.
Entity disambiguation: Sometimes it is possible that entities are misclassified, hence creating a validation layer on top of the results is useful. Use of knowledge graphs can be exploited for this purposes. The popular knowledge graphs are – Google Knowledge Graph, IBM Watson and Wikipedia. 

B. Topic Modeling
Topic modeling is a process of automatically identifying the topics present in a text corpus, it derives the hidden patterns among the words in the corpus in an unsupervised manner. Topics are defined as “a repeating pattern of co-occurring terms in a corpus”. A good topic model results in – “health”, “doctor”, “patient”, “hospital” for a topic – Healthcare, and “farm”, “crops”, “wheat” for a topic – “Farming”.
Latent Dirichlet Allocation (LDA) is the most popular topic modelling technique, Following is the code to implement topic modeling using LDA in python. For a detailed explanation about its working and implementation, check the complete article here.

C.  N-Grams as Features
A combination of N words together are called N-Grams. N grams (N > 1) are generally more informative as compared to words (Unigrams) as features. Also, bigrams (N = 2) are considered as the most important features of all the others.
 
3.3 Statistical Features
Text data can also be quantified directly into numbers using several techniques described in this section:
A.  Term Frequency – Inverse Document Frequency (TF – IDF)
TF-IDF is a weighted model commonly used for information retrieval problems. It aims to convert the text documents into vector models on the basis of occurrence of words in the documents without taking considering the exact ordering. 
TF . IDF – TF IDF formula gives the relative importance of a term in a corpus (list of documents), given by the following formula below. Following is the code using python’s scikit learn package to convert a text into tf idf vectors:
￼
B. Count / Density / Readability Features
Count or Density based features can also be used in models and analysis. These features might seem trivial but shows a great impact in learning models. Some of the features are: Word Count, Sentence Count, Punctuation Counts and Industry specific word counts. Other types of measures include readability measures such as syllable counts, smog index and flesch reading ease. Refer to Textstat library to create such features.

3.4 Word Embedding (text vectors)
Word embedding is the modern way of representing words as vectors. The aim of word embedding is to redefine the high dimensional word features into low dimensional feature vectors by preserving the contextual similarity in the corpus. They are widely used in deep learning models such as Convolutional Neural Networks and Recurrent Neural Networks.
Word2Vec and GloVe are the two popular models to create word embedding of a text. These models takes a text corpus as input and produces the word vectors as output.
______________________________________________________________________________________

4. Important tasks of NLP

4.1 Text Classification
Text classification is one of the classical problem of NLP. Notorious examples include – Email Spam Identification, topic classification of news, sentiment classification and organization of web pages by search engines.

4.2 Text Matching / Similarity
One of the important areas of NLP is the matching of text objects to find similarities. Important applications of text matching includes automatic spelling correction, data de-duplication and genome analysis etc.
A. Levenshtein Distance – The Levenshtein distance between two strings is defined as the minimum number of edits needed to transform one string into the other, with the allowable edit operations being insertion, deletion, or substitution of a single character.
B. Phonetic Matching – A Phonetic matching algorithm takes a keyword as input (person’s name, location name etc) and produces a character string that identifies a set of words that are (roughly) phonetically similar. It is very useful for searching large text corpuses, correcting spelling errors and matching relevant names. Soundex and Metaphone are two main phonetic algorithms used for this purpose. Python’s module Fuzzy is used to compute soundex strings for different words.
C. Flexible String Matching – A complete text matching system includes different algorithms pipelined together to compute variety of text variations. Regular expressions are really helpful for this purposes as well. Another common techniques include – exact string matching, lemmatized matching, and compact matching (takes care of spaces, punctuation’s, slangs etc).
D. Cosine Similarity – W hen the text is represented as vector notation, a general cosine similarity can also be applied in order to measure vectorized similarity.

4.3 Coreference Resolution
Coreference Resolution is a process of finding relational links among the words (or phrases) within the sentences. Consider an example sentence: ” Donald went to John’s office to see the new table. He looked at it for an hour.“
Humans can quickly figure out that “he” denotes Donald (and not John), and that “it” denotes the table (and not John’s office). Coreference Resolution is the component of NLP that does this job automatically. It is used in document summarization, question answering, and information extraction. Stanford CoreNLP provides a python wrapper for commercial purposes.

4.4 Other NLP problems / tasks
* Text Summarization – Given a text article or paragraph, summarize it automatically to produce most important and relevant sentences in order.
* Machine Translation – Automatically translate text from one human language to another by taking care of grammar, semantics and information about the real world, etc.
* Natural Language Generation and Understanding – Convert information from computer databases or semantic intents into readable human language is called language generation. Converting chunks of text into more logical structures that are easier for computer programs to manipulate is called language understanding.
* Optical Character Recognition – Given an image representing printed text, determine the corresponding text.
* Document to Information – This involves parsing of textual data present in documents (websites, files, pdfs and images) to analyzable and clean format.
______________________________________________________________________________________

5. Important Libraries for NLP (python)
* Scikit-learn: Machine learning in Python
* Natural Language Toolkit (NLTK): The complete toolkit for all NLP techniques.
* Pattern – A web mining module for the with tools for NLP and machine learning.
* TextBlob – Easy to use nl p tools API, built on top of NLTK and Pattern.
* spaCy – Industrial strength N LP with Python and Cython.
* Gensim – Topic Modelling for Humans
* Stanford Core NLP – NLP services and packages by Stanford NLP Group.
 