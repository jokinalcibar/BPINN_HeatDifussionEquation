#!/bin/bash

echo "Starting ML pipeline with all YAML configurations..."
echo "-----------------------------------------------"

for config in configs/*.yaml; do
    echo "Executing configuration: $config"
    echo "-----------------------------------------------"
    python main_v2.py --config "$config"
    
    # Check if the command succeeded
    if [ $? -eq 0 ]; then
        echo "Successfully executed: $config"
    else
        echo "Error executing: $config"
    fi
    
    echo "-----------------------------------------------"
done

echo "All configurations processed."