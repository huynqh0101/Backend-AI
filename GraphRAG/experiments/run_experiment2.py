import json
import os
import numpy as np
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge import Rouge
from nltk.translate.meteor_score import meteor_score

# Download required NLTK data
try:
    nltk.data.find('wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('omw-1.4')
except LookupError:
    nltk.download('omw-1.4')

class RetrievalEvaluator:
    def __init__(self):
        """Initialize evaluator"""
        self.rouge = Rouge()
        self.smoothing = SmoothingFunction().method1
    
    def get_scores(self, retrieved, reference):
        """
        Calculate BLEU, ROUGE, METEOR scores
        Tham khảo từ RAG_gpt.py
        """
        # Combine retrieved chunks into single text
        if isinstance(retrieved, list) and len(retrieved) > 0 and isinstance(retrieved[0], dict):
            hypothesis = ' '.join([c['content'] for c in retrieved])
        else:
            hypothesis = str(retrieved)
        
        # Combine reference into single text
        if isinstance(reference, list):
            reference_text = ' '.join(reference)
        else:
            reference_text = str(reference)
        
        # Handle empty strings
        if not hypothesis.strip() or not reference_text.strip():
            return 0.0, 0.0, 0.0
        
        # Tokenize
        hypothesis_tokens = hypothesis.split()
        reference_tokens = reference_text.split()
        
        # Calculate BLEU
        try:
            bleu = sentence_bleu(
                [reference_tokens], 
                hypothesis_tokens, 
                smoothing_function=self.smoothing
            )
        except:
            bleu = 0.0
        
        # Calculate ROUGE
        try:
            rouge_score = self.rouge.get_scores(hypothesis, reference_text)[0]["rouge-l"]["f"]
        except:
            rouge_score = 0.0
        
        # Calculate METEOR
        try:
            meteor = meteor_score([reference_tokens], hypothesis_tokens)
        except:
            meteor = 0.0
        
        return bleu, rouge_score, meteor
    
    def evaluate_single_query(self, item):
        """Evaluate single query"""
        question = item.get('question', '')
        retrieved = item.get('retrieved_chunks', [])
        reference = item.get('reference_answer', [])
        
        # Calculate scores
        bleu, rouge, meteor = self.get_scores(retrieved, reference)
        
        return {
            'id': item.get('id', -1),
            'question': question,
            'BLEU': bleu,
            'ROUGE': rouge,
            'METEOR': meteor,
            'token_usage': item.get('token_usage', 0)
        }
    
    def evaluate_dataset(self, data, output_dir="results/retrieval_eval"):
        """Evaluate entire dataset"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize scores
        scores = {"BLEU": [], "ROUGE": [], "METEOR": []}
        log = []
        
        print(f"\nEvaluating {len(data)} queries...")
        print("="*80)
        
        for idx, item in enumerate(data):
            # Skip items without question
            if 'question' not in item:
                continue
            
            # Evaluate
            result = self.evaluate_single_query(item)
            
            # Store scores
            scores["BLEU"].append(result['BLEU'])
            scores["ROUGE"].append(result['ROUGE'])
            scores["METEOR"].append(result['METEOR'])
            log.append(result)
            
            # Print progress
            if (idx + 1) % 10 == 0:
                print(f"Processed {idx + 1} queries - Latest: BLEU={result['BLEU']:.4f}, ROUGE={result['ROUGE']:.4f}, METEOR={result['METEOR']:.4f}")
        
        print("="*80)
        print(f"Successfully evaluated {len(log)} queries")
        
        # Save results
        self.save_results(scores, log, output_dir)
        
        return scores, log
    
    def save_results(self, scores, log, output_dir):
        """Save evaluation results"""
        # Calculate mean scores
        mean_scores = {
            metric: sum(values) / len(values) if values else 0.0 
            for metric, values in scores.items()
        }
        
        # Save mean scores to text file
        results_txt = os.path.join(output_dir, "retrieval_results.txt")
        with open(results_txt, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("RETRIEVAL EVALUATION RESULTS\n")
            f.write("="*80 + "\n\n")
            for metric, score in mean_scores.items():
                f.write(f"{metric}: {score:.4f}\n")
            f.write(f"\nTotal Queries: {len(log)}\n")
            f.write(f"Total Tokens: {sum([item['token_usage'] for item in log])}\n")
            f.write(f"Avg Tokens/Query: {np.mean([item['token_usage'] for item in log]):.2f}\n")
        
        # Save detailed log to JSON
        log_json = os.path.join(output_dir, "retrieval_log.json")
        with open(log_json, 'w', encoding='utf-8') as f:
            json.dump(log, f, ensure_ascii=False, indent=2)
        
        # Save summary
        summary_json = os.path.join(output_dir, "retrieval_summary.json")
        summary = {
            "mean_scores": mean_scores,
            "total_queries": len(log),
            "total_tokens": sum([item['token_usage'] for item in log]),
            "avg_tokens": float(np.mean([item['token_usage'] for item in log]))
        }
        with open(summary_json, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f"\n✓ Results saved to {output_dir}/")
        print(f"  - Text results: retrieval_results.txt")
        print(f"  - Detailed log: retrieval_log.json")
        print(f"  - Summary: retrieval_summary.json")


def main():
    # Load data
    input_file = "output/ket_qua_thuc_nghiem_rankv1.json"
    output_dir = "results/retrieval_eval"
    
    print(f"Loading data from {input_file}...")
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} items")
    
    # Initialize evaluator
    evaluator = RetrievalEvaluator()
    
    # Run evaluation
    scores, log = evaluator.evaluate_dataset(data, output_dir)
    
    # Print summary
    print("\n" + "="*80)
    print("EVALUATION SUMMARY")
    print("="*80)
    mean_scores = {
        metric: sum(values) / len(values) if values else 0.0 
        for metric, values in scores.items()
    }
    
    for metric, score in mean_scores.items():
        print(f"{metric}: {score:.4f}")
    
    print(f"\nTotal Queries: {len(log)}")
    print(f"Total Tokens: {sum([item['token_usage'] for item in log])}")
    print(f"Avg Tokens/Query: {np.mean([item['token_usage'] for item in log]):.2f}")
    print("="*80)


if __name__ == "__main__":
    main()