#!/bin/bash

seed=1234

echo "Starting ML pipeline with all YAML configurations..."
echo "-----------------------------------------------"

for i in {0..9}; do
for config in configs/*.yaml; do
    echo "Executing configuration: $config"
    echo "-----------------------------------------------"
    #python main_V3.py --config "$config" --params '{"seed":1234}'
    python main_V3.py --config "$config" --params "{\"seed\":${seed}}"
    
    # Check if the command succeeded
    if [ $? -eq 0 ]; then
        echo "Successfully executed: $config"
    else
        echo "Error executing: $config"
    fi
    
    echo "-----------------------------------------------"
done #for config
seed=$((seed + 1))
done #for i

echo "All configurations processed."
