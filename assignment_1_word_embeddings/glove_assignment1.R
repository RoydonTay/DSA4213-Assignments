# Load required libraries
# Load the packages
library(dplyr)
library(stringr)
library(textstem)
library(text2vec)
library(lsa)

# Read the CSV file
df <- read.csv("combined_emotion.csv", header = TRUE, stringsAsFactors = FALSE)

# Function to tokenize text (equivalent to simple_preprocess)
simple_preprocess <- function(text) {
  # Convert to lowercase, remove punctuation, split into words
  text %>%
    str_to_lower() %>%
    str_replace_all("[^a-zA-Z\\s]", "") %>%
    str_squish() %>%
    str_split("\\s+") %>%
    unlist() %>%
    .[. != ""]  # Remove empty strings
}

# Function to lemmatize words
lemmatize_words <- function(words) {
  textstem::lemmatize_words(words)  # Using textstem package
}

# Create list of word tokenized sentences
sentences <- df$sentence %>%
  # Handle non-string values (convert NA or non-character to empty string)
  sapply(function(x) if(is.character(x) && !is.na(x)) str_to_lower(x) else "") %>%
  # Apply simple preprocessing (tokenization)
  lapply(simple_preprocess) %>%
  # Apply lemmatization
  lapply(lemmatize_words)

# Tokenize the sentences
tokens <- word_tokenizer(sentences)

# Create an iterator over the tokens
it <- itoken(tokens, progressbar = FALSE)

# Build the vocabulary
vocab <- create_vocabulary(it)

# Prune the vocabulary (optional: remove infrequent or frequent terms)
vocab <- prune_vocabulary(vocab, term_count_min = 5)

# Create a term-co-occurrence matrix (TCM)
tcm <- create_tcm(it, vectorizer = vocab_vectorizer(vocab), skip_grams_window = 5)

# Define the GloVe model
glove <- GlobalVectors$new(rank = 50, x_max = 10)  # rank = embedding dimensions

# Fit the GloVe model
word_vectors <- glove$fit_transform(tcm, n_iter = 20, convergence_tol = 0.01)

# Combine word and context embeddings (optional)
word_vectors <- word_vectors + t(glove$components)

top_k_similar = function(query_word, k) {
  similarities = numeric(nrow(word_vectors))
  for (i in 1:nrow(word_vectors)) {
    curr_word <- rownames(word_vectors)[i]
    similarities[i] <- cosine(word_vectors[query_word, ], word_vectors[curr_word, ])
  }
  top_indices = order(similarities, decreasing = TRUE)[1:k]
  res = c()
  for (j in 2:length(top_indices)) {
    curr_word <- rownames(word_vectors)[arrayInd(top_indices[j], dim(word_vectors))[,1]]
    res = c(res, curr_word)
  }
  return(res)
}
  
top_k_similar("mad", 10)
top_k_similar("sorry", 10)
top_k_similar("glad", 10)
top_k_similar("meat", 10)
top_k_similar("music", 10)


# tune the model hyperparameters
i = 1
glove_vectors = list()
for (window in c(5, 10, 15)){
  for (rank in c(100, 200, 300)){
    # Create a term-co-occurrence matrix (TCM)
    tcm <- create_tcm(it, vectorizer = vocab_vectorizer(vocab), skip_grams_window = window)
    
    # Define the GloVe model
    glove <- GlobalVectors$new(rank = rank, x_max = 10)  # rank = embedding dimensions
    
    print(paste("Window length: ", window, ", Vector dimensions: ", rank))
    
    # Fit the GloVe model
    word_vectors <- glove$fit_transform(tcm, n_iter = 10, convergence_tol = 0.01)
    
    # Combine word and context embeddings (optional)
    word_vectors <- word_vectors + t(glove$components)
    
    glove_vectors[[i]] = word_vectors
    i = i + 1
  }
}

# function to compute cosine similarity
cosine_sim <- function(w1, w2, embeddings) {
  words_in_glove <- rownames(embeddings)   # get vocab from current model
  
  # Skip if not in vocab
  if (!(w1 %in% words_in_glove) | !(w2 %in% words_in_glove)) {
    return(NA_real_)
  }
  v1 <- embeddings[w1, ]
  v2 <- embeddings[w2, ]
  return(cosine(v1, v2))
}

# Load wordsim
wordsim <- read.csv('wordsim353_combined.csv')
colnames(wordsim) <- c("word1", "word2", "score")

# Loop over models
results_all <- list()
i <- 1
for (wv in glove_vectors) {
  results <- wordsim %>%
    rowwise() %>%
    mutate(
      model_sim = cosine_sim(word1, word2, wv)
    ) %>%
    ungroup()
  
  # Filter out OOV pairs
  results_filtered <- results %>% filter(!is.na(model_sim))
  spearman_corr <- cor(results_filtered$score, results_filtered$model_sim, method = "spearman")
  
  cat("Model", i, 
      "Spearman:", round(spearman_corr, 3), "\n")
  
  results_all[[i]] <- list(spearman = spearman_corr)
  i <- i + 1
}


library(ggplot2)

# Perform PCA to reduce dimensions to 2D
set.seed(42)
random_indices <- sample(nrow(word_vectors), 50)
pca <- prcomp(word_vectors[random_indices,], center = TRUE, scale. = TRUE)
word_vectors_pca <- data.frame(pca$x[, 1:2])
word_vectors_pca$word <- rownames(word_vectors)[random_indices]

# Plot the embeddings
ggplot(word_vectors_pca, aes(x = PC1, y = PC2, label = word)) +
  geom_point() +
  geom_text(aes(label = word), hjust = 0, vjust = 1, size = 3) +
  theme_minimal() +
  labs(title = "Word Embeddings Visualization", x = "PC1", y = "PC2")


# Perform PCA to reduce dimensions to 2D
set.seed(21)
random_indices <- sample(nrow(word_vectors), 50)
pca <- prcomp(word_vectors[random_indices,], center = TRUE, scale. = TRUE)
word_vectors_pca <- data.frame(pca$x[, 1:2])
word_vectors_pca$word <- rownames(word_vectors)[random_indices]

# Plot the embeddings
ggplot(word_vectors_pca, aes(x = PC1, y = PC2, label = word)) +
  geom_point() +
  geom_text(aes(label = word), hjust = 0, vjust = 1, size = 3) +
  theme_minimal() +
  labs(title = "Word Embeddings Visualization", x = "PC1", y = "PC2")


# Test best model on Sentiment analysis task

# Re-train best model with best params
tcm <- create_tcm(it, vectorizer = vocab_vectorizer(vocab), skip_grams_window = 10)

glove <- GlobalVectors$new(rank = 200, x_max = 10)  # rank = embedding dimensions

word_vectors <- glove$fit_transform(tcm, n_iter = 20, convergence_tol = 0.01)

word_vectors <- word_vectors + t(glove$components)

# Load required libraries for sentiment analysis
library(randomForest)
library(caret)

# Create train and test sets (same as Python notebook)
# Test samples: last 200 rows
test_df <- df[(nrow(df)-199):nrow(df), ]

# Train samples: 800 rows before test samples (rows -1000 to -200)
train_df <- df[(nrow(df)-999):(nrow(df)-200), ]

cat("Train samples:", nrow(train_df), "\n")
cat("Test samples:", nrow(test_df), "\n")

# Check emotion distribution
cat("Train emotion distribution:\n")
print(table(train_df$emotion))
cat("Test emotion distribution:\n")
print(table(test_df$emotion))

# Function to get sentence embedding by averaging word embeddings
get_sentence_embedding_glove <- function(sentence, word_vectors) {
  # Tokenize and lemmatize the sentence
  tokens <- sentence %>%
    str_to_lower() %>%
    simple_preprocess() %>%
    lemmatize_words()
  
  # Get embeddings for words that exist in vocabulary
  vectors <- list()
  vocab_words <- rownames(word_vectors)
  
  for (word in tokens) {
    if (word %in% vocab_words) {
      vectors[[length(vectors) + 1]] <- word_vectors[word, ]
    }
  }
  
  # Return average if we have vectors, otherwise return zero vector
  if (length(vectors) > 0) {
    return(colMeans(do.call(rbind, vectors)))
  } else {
    return(rep(0, ncol(word_vectors)))
  }
}

# Create sentence embeddings for train and test sets
cat("Creating sentence embeddings...\n")

# Train embeddings
train_embeddings <- t(sapply(train_df$sentence, function(x) {
  get_sentence_embedding_glove(x, word_vectors)
}))

# Test embeddings
test_embeddings <- t(sapply(test_df$sentence, function(x) {
  get_sentence_embedding_glove(x, word_vectors)
}))

# Prepare data for classification
X_train <- train_embeddings
y_train <- as.factor(train_df$emotion)
X_test <- test_embeddings
y_test <- as.factor(test_df$emotion)

cat("Training Random Forest classifier...\n")

# Train Random Forest classifier
rf_model <- randomForest(x = X_train, y = y_train, 
                        ntree = 100, 
                        random_state = 42,
                        importance = TRUE)

# Make predictions
y_pred <- predict(rf_model, X_test)

# Calculate accuracy
accuracy <- sum(y_pred == y_test) / length(y_test)
cat("GloVe Embeddings - Accuracy:", round(accuracy, 4), "\n")

# Print confusion matrix and detailed metrics
conf_matrix <- confusionMatrix(y_pred, y_test)
print(conf_matrix)



