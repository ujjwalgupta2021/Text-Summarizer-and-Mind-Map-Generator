import nltk
from mindmap import get_important_sentences, gen_sim_matrix, stop_words
import networkx as nx

# Updated: Generate summary with dynamic top_n based on % of original
def generate_summary_auto(data, target_percent=0.2):  # Keep ~20% of original sentences
    sentence_tokens = nltk.sent_tokenize(data)
    total_sentences = len(sentence_tokens)
    
    # Auto-tune top_n
    top_n = max(5, int(total_sentences * target_percent))  # Always keep at least 5
    
    summarized_text = []
    sentences = get_important_sentences(data)
    sentence_similarity_matrix = gen_sim_matrix(sentences, stop_words)
    sentence_similarity_graph = nx.from_numpy_array(sentence_similarity_matrix)
    scores = nx.pagerank(sentence_similarity_graph)
    ranked_sentences = sorted(((scores[i], s) for i, s in enumerate(sentences)), reverse=True)
    
    upper_limit = min(len(ranked_sentences), top_n)
    for i in range(upper_limit):
        summarized_text.append(" ".join(ranked_sentences[i][1]))
    
    summary = " ".join(summarized_text)
    return summary

# Calculate Reduction Percentage
def calculate_reduction_percentage(original_text, summary_text):
    original_len = len(nltk.sent_tokenize(original_text))
    summary_len = len(nltk.sent_tokenize(summary_text))
    
    reduction = (original_len - summary_len) / original_len * 100
    return round(reduction, 2)

# Example usage:
from mindmap import scrape_data

original = scrape_data("https://en.wikipedia.org/wiki/Artificial_intelligence")  # or load a text file
summary = generate_summary_auto(original, target_percent=0.2)

reduction_percent = calculate_reduction_percentage(original, summary)
print(f"📉 Summary reduced the text by {reduction_percent}%\n")
# print("📝 Summary:\n", summary)
