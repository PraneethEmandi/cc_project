import tensorflow as tf

# List all physical devices detected by TensorFlow, including GPUs
physical_devices = tf.config.list_physical_devices('GPU')

if physical_devices:
    print("GPU(s) available:")
    for gpu in physical_devices:
        print(f"  {gpu}")
else:
    print("No GPU(s) found by TensorFlow.")