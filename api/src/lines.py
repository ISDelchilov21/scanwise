import statistics

from pytesseract import pytesseract, Output
import cv2
class DetectLines:
    def __init__(self, psm=4, mark_columns=False):
        # psm 4 = one column (keeps receipt rows together), 3 = automatic layout
        # mark_columns: put " | " between words that are far apart (the columns of an invoice)
        self.psm = psm
        self.mark_columns = mark_columns

    def detecting_text_location(self, image):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(
            image,
            lang="eng",
            output_type=Output.DICT,
            config=f"--psm {self.psm}",
        )
    
        return data

    
    def get_lines(self, data):
        lines = {}
        for i, word in enumerate(data["text"]):
            if not word.strip():
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append(i)  # the word's index, so we can look up its position

        heights = [data["height"][i] for ids in lines.values() for i in ids]
        column_gap = 1.5 * statistics.median(heights) if heights else 0  # much wider than a space
        return [self.join_words(data, ids, column_gap) for ids in lines.values()]

    def join_words(self, data, ids, column_gap):
        text = data["text"][ids[0]]
        for before, after in zip(ids, ids[1:]):
            gap = data["left"][after] - (data["left"][before] + data["width"][before])
            separator = " | " if self.mark_columns and gap > column_gap else " "
            text += separator + data["text"][after]
        return text

    def det_ext_lines(self, image):
        data = self.detecting_text_location(image)
        return self.get_lines(data)