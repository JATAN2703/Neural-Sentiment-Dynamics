# models.py

import torch
import torch.nn as nn
from torch import optim
import numpy as np
import random
from sentiment_data import *
import torch.nn.functional as F
#import matplotlib.pyplot as plt


class SentimentClassifier(object):
    """
    Sentiment classifier base type
    """

    def predict(self, ex_words: List[str]) -> int:
        """
        Makes a prediction on the given sentence
        :param ex_words: words to predict on
        :return: 0 or 1 with the label
        """
        raise Exception("Don't call me, call my subclasses")

    def predict_all(self, all_ex_words: List[List[str]]) -> List[int]:
        """
        You can leave this method with its default implementation, or you can override it to a batched version of
        prediction if you'd like. Since testing only happens once, this is less critical to optimize than training
        for the purposes of this assignment.
        :param all_ex_words: A list of all exs to do prediction on
        :return:
        """
        return [self.predict(ex_words) for ex_words in all_ex_words]


class TrivialSentimentClassifier(SentimentClassifier):
    def predict(self, ex_words: List[str]) -> int:
        """
        :param ex:
        :return: 1, always predicts positive class
        """
        return 1


class DAN(nn.Module):
    """
    Deep Averaging Network model
    """
    def __init__(self, word_embeddings: WordEmbeddings, hidden_dim: int, output_dim: int):
        super(DAN, self).__init__()
        self.embedding_layer = word_embeddings.get_initialized_embedding_layer(frozen=True)
        
        #vocab_size = len(word_embeddings.word_indexer)
        #embedding_dim = 300  
        #self.embedding_layer = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        self.embedding_layer.padding_idx = 0
        embedding_dim = self.embedding_layer.embedding_dim

        self.linear1 = nn.Linear(embedding_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, word_indices_batch: torch.Tensor) -> torch.Tensor:
        """
        :param word_indices_batch: A tensor of shape (batch_size, max_seq_length)
        :return: A tensor of log-probabilities of shape (batch_size, output_dim)
        """
        embedded = self.embedding_layer(word_indices_batch)
        averaged = torch.mean(embedded, dim=1)
        hidden = self.relu(self.linear1(averaged))
        output = self.linear2(hidden)

        return F.log_softmax(output, dim=1)
    
class CNN(nn.Module):
    """
    Convolutional Neural Network model for Part 2
    """
    def __init__(self, word_embeddings: WordEmbeddings, num_filters: int, kernel_size: int, output_dim: int):
        super(CNN, self).__init__()
        self.embedding_layer = word_embeddings.get_initialized_embedding_layer(frozen=True)
        self.embedding_layer.padding_idx = 0
        embedding_dim = self.embedding_layer.embedding_dim

        self.conv_layer = nn.Conv1d(in_channels=embedding_dim, out_channels=num_filters, kernel_size=kernel_size)
        self.linear_layer = nn.Linear(num_filters, output_dim)
        self.relu = nn.ReLU()

    def forward(self, word_indices_batch: torch.Tensor) -> torch.Tensor:
        """
        :param word_indices_batch: A tensor of shape (batch_size, max_seq_length)
        :return: A tensor of log-probabilities of shape (batch_size, output_dim)
        """

        embedded = self.embedding_layer(word_indices_batch)

        permuted = embedded.permute(0, 2, 1)
        convoluted = self.relu(self.conv_layer(permuted))
        pooled = F.max_pool1d(convoluted, kernel_size=convoluted.shape[2])
        squeezed = pooled.squeeze(2)

        output = self.linear_layer(squeezed)
        return F.log_softmax(output, dim=1)

class NeuralSentimentClassifier(SentimentClassifier):
    """
    Implement your NeuralSentimentClassifier here. This should wrap an instance of the network with learned weights
    along with everything needed to run it on new data (word embeddings, etc.)
    """
    def __init__(self, model: nn.Module, word_embeddings: WordEmbeddings):
        self.model = model
        self.word_embeddings = word_embeddings

    def predict(self, ex_words: List[str]) -> int:
        self.model.eval()

        if hasattr(self.model, 'conv_layer'):
            kernel_size = self.model.conv_layer.kernel_size[0]
            if len(ex_words) < kernel_size:
                return 1

        indexed_words = [self.word_embeddings.word_indexer.index_of(word) if self.word_embeddings.word_indexer.index_of(word) != -1 else self.word_embeddings.word_indexer.index_of("UNK") for word in ex_words]

        input_tensor = torch.tensor([indexed_words], dtype=torch.long)
        
        with torch.no_grad(): 
            log_probs = self.model(input_tensor)
        
        prediction = torch.argmax(log_probs, dim=1).item()
        return prediction

def _train_model(args, train_exs: List[SentimentExample], dev_exs: List[SentimentExample], word_embeddings: WordEmbeddings, model: nn.Module) -> NeuralSentimentClassifier:
    """
    Generic training loop for a PyTorch model.
    """
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.NLLLoss()

    #train_losses = []
    #dev_losses = []

    for epoch in range(args.num_epochs):
        random.shuffle(train_exs)
        model.train() 
        total_train_loss = 0

        batch_starts = range(0, len(train_exs), args.batch_size)
        for batch_start in batch_starts:
            batch_exs = train_exs[batch_start:batch_start + args.batch_size]
            max_len = max(len(ex.words) for ex in batch_exs)

            if args.model == 'CNN' and max_len < model.conv_layer.kernel_size[0]:
                continue
            

            batch_indices = torch.zeros((len(batch_exs), max_len), dtype=torch.long)
            batch_labels = torch.zeros(len(batch_exs), dtype=torch.long)
            for i, ex in enumerate(batch_exs):
                words = ex.words
                indices = [word_embeddings.word_indexer.index_of(w) if word_embeddings.word_indexer.index_of(w) != -1 else word_embeddings.word_indexer.index_of("UNK") for w in words]
                batch_indices[i, :len(indices)] = torch.tensor(indices)
                batch_labels[i] = ex.label

            optimizer.zero_grad()
            log_probs = model(batch_indices)
            loss = criterion(log_probs, batch_labels)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(batch_starts)
        print(f"Epoch {epoch + 1}, Average Train Loss: {avg_train_loss}")

        
        '''
        model.eval()
        total_dev_loss = 0
        with torch.no_grad():
            dev_batch_starts = range(0, len(dev_exs), args.batch_size)
            for batch_start in dev_batch_starts:
                batch_exs = dev_exs[batch_start:batch_start + args.batch_size]
                max_len = max(len(ex.words) for ex in batch_exs)

                if args.model == 'CNN' and max_len < model.conv_layer.kernel_size[0]:
                    continue

                batch_indices = torch.zeros((len(batch_exs), max_len), dtype=torch.long)
                batch_labels = torch.zeros(len(batch_exs), dtype=torch.long)
                for i, ex in enumerate(batch_exs):
                    words = ex.words
                    indices = [word_embeddings.word_indexer.index_of(w) if word_embeddings.word_indexer.index_of(w) != -1 else word_embeddings.word_indexer.index_of("UNK") for w in words]
                    batch_indices[i, :len(indices)] = torch.tensor(indices)
                    batch_labels[i] = ex.label
                
                log_probs = model(batch_indices)
                loss = criterion(log_probs, batch_labels)
                total_dev_loss += loss.item()
        
        avg_dev_loss = total_dev_loss / len(dev_batch_starts)
        dev_losses.append(avg_dev_loss)
        print(f"Epoch {epoch + 1}, Average Dev Loss: {avg_dev_loss}")

    # Plotting 
    plt.figure()
    plt.plot(range(1, args.num_epochs + 1), train_losses, label='Training Loss')
    plt.plot(range(1, args.num_epochs + 1), dev_losses, label='Development Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (NLL)')
    plt.title(f'{args.model} Loss Curves')
    plt.legend()
    plt.savefig(f'{args.model}_loss_curves.png')
    print(f"\nSaved loss curve plot to {args.model}_loss_curves.png")

    '''
    
    return NeuralSentimentClassifier(model, word_embeddings)


def train_deep_averaging_network(args, train_exs: List[SentimentExample], dev_exs: List[SentimentExample], word_embeddings: WordEmbeddings) -> NeuralSentimentClassifier:
    """
    :param args: Command-line args so you can access them here
    :param train_exs: training examples
    :param dev_exs: development set, in case you wish to evaluate your model during training
    :param word_embeddings: set of loaded word embeddings
    :return: A trained NeuralSentimentClassifier model
    """
    print("Training Deep Averaging Network...")
    output_dim = 2 
    model = DAN(word_embeddings, args.hidden_size, output_dim)
    return _train_model(args, train_exs, dev_exs, word_embeddings, model)




def train_CNN(args, train_exs: List[SentimentExample], dev_exs: List[SentimentExample], word_embeddings: WordEmbeddings) -> NeuralSentimentClassifier:
    """
    Main training func for CNN model.
    """
    print("Training Convolutional Neural Network...")
    output_dim = 2
    num_filters = 100
    kernel_size = 3
    model = CNN(word_embeddings, num_filters, kernel_size, output_dim)
    return _train_model(args, train_exs, dev_exs, word_embeddings, model)

