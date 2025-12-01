import os
from pdf2image import convert_from_path
from uuid import uuid4

def pdf_to_images(pdf_path, output_directory, dpi=300):
    # Check if the output directory exists, if not create i
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
    
    # Convert PDF to images
    images = convert_from_path(pdf_path, dpi=dpi)
    
    # Save each page as an image
    for page_number, image in enumerate(images, start=1):
        image_path = os.path.join(output_directory, f"page_{page_number}.png")
        image.save(image_path, 'PNG')
        print(f"Saved: {image_path}")
        

if __name__ == "__main__":
    pdf_path = "./Binder1.pdf"
    output_path = "./output"

    pdf_to_images(pdf_path, output_directory=output_path)