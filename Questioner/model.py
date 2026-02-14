import subprocess
import time
import sys
import os
import json
from datetime import datetime
from openai import OpenAI

def start_server(model_id):
    """Launches the MLX server and waits until it is ready."""
    print(f"--- Launching MLX Server: {model_id} ---")
    process = subprocess.Popen(
        [sys.executable, "-m", "mlx_lm.server", "--model", model_id],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    for line in process.stdout:
        if "Starting httpd" in line:
            break
    time.sleep(2)
    return process

def chat_with_model(model_id, prompt_input, temp, max_tokens=500):
    """Sends prompt and streams the response while capturing text."""
    client = OpenAI(base_url="http://localhost:8080/v1", api_key="not-needed")
    
    stream = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt_input}],
        temperature=temp,
        max_tokens=max_tokens,
        stream=True
    )
    
    full_response = ""
    for chunk in stream:
        content = chunk.choices[0].delta.content
        if content:
            print(content, end="", flush=True)
            full_response += content
    return full_response

def scientific_loop(model_id, prompt_input, trials_per_temp=3):
    """
    Runs a range of temperatures with multiple trials for each.
    Saves everything into a structured JSON for later analysis.
    """
    # Define the range: 0.0 to 1.0 in increments of 0.2
    test_temps = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    base_path = "/Users/hamza/Code/LearningAI/temptest"
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_folder = os.path.join(base_path, f"ScientificRun_{timestamp}")
    os.makedirs(run_folder, exist_ok=True)

    # This dictionary will hold all our data
    experiment_data = {
        "metadata": {
            "model_id": model_id,
            "timestamp": timestamp,
            "prompt": prompt_input.strip(),
            "trials_per_temp": trials_per_temp
        },
        "results": []
    }

    for t in test_temps:
        print(f"\n{'='*20}\nTESTING TEMPERATURE: {t}\n{'='*20}")
        
        for trial in range(1, trials_per_temp + 1):
            print(f"\n[Trial {trial}/{trials_per_temp}]")
            
            start_time = time.time()
            response = chat_with_model(model_id, prompt_input, temp=t)
            duration = round(time.time() - start_time, 2)
            
            # Record each trial as a small object
            experiment_data["results"].append({
                "temperature": t,
                "trial_number": trial,
                "duration_seconds": duration,
                "response_text": response
            })

    # Save the entire experiment to one JSON file
    json_path = os.path.join(run_folder, "experiment_results.json")
    with open(json_path, "w") as f:
        json.dump(experiment_data, f, indent=4)
        
    print(f"\n\n--- EXPERIMENT COMPLETE ---")
    print(f"Total entries saved: {len(experiment_data['results'])}")
    print(f"File saved to: {json_path}")

# --- EXECUTION ---

MODEL_ID = "mlx-community/Llama-3.2-3B-Instruct-4bit"
current_server = None

try:
    current_server = start_server(MODEL_ID)
    
    # Using a structured prompt for better comparative analysis
    my_prompt = """
    You are a inspired/speculative person. And your sole job is to think and generate ideas for software/tools/businesses/anything else
    Generate 10 ideas for a range of different things. 
    Ensure your output is only structured with a numbered List which each element starting with "I want to make" Then the idea
    """

    scientific_loop(MODEL_ID, my_prompt, trials_per_temp=3)

except KeyboardInterrupt:
    print("\n[Stopped by User]")
finally:
    if current_server:
        current_server.terminate()
        current_server.wait()