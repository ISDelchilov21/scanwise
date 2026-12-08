from pytesseract import pytesseract, Output
import cv2
class DetectLines:
    def __init__(self):
        pass

    def detecting_text_location(self, image):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(
            image,
            lang="eng",
            output_type=Output.DICT,
            config="--psm 4",
        )
    
        return data

    
    def get_lines(self, data):
        lines = {}
        for i, word in enumerate(data["text"]):
            if not word.strip():
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append(word)
            
        return [" ".join(words) for words in lines.values()]

    def det_ext_lines(self, image):
        data = self.detecting_text_location(image)
        return self.get_lines(data)