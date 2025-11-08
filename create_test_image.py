
from PIL import Image
import numpy as np

# Create an array of random bytes
random_bytes = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)

# Create an image from the array
img = Image.fromarray(random_bytes)
img.save('your_carrier_image.png')
