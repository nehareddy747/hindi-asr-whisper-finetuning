# Error Taxonomy
Total error samples analysed: 19

| Category | Count | % | Example Reference | Example Prediction | Cause |
|---|---|---|---|---|---|
| deletion | 1 | 5.3% | छोटों को प्यार दो | चोटूंको प्यार्दो | Word dropped — model skips low-energy or fast-spoken syllables |
| insertion | 1 | 5.3% | हर दिन एक नया मौका है | रव तर तर तर तर तर तर तर तर तर तर तर तर त | Extra word added — model hallucinates filler words common in Hindi speech |
| number_error | 3 | 15.8% | दोस्ती एक अनमोल रिश्ता है | दूस्ती एक अन्मोल रिष्टा है | Number word vs digit form mismatch — Whisper inconsistently transcribes Hindi numerals |
| proper_noun_risk | 11 | 57.9% | आज का मौसम बहुत सुहावना है | आजका मोसम बहुत सुहावना है | Named entities (persons/places) transcribed phonetically with wrong spelling |
| schwa_deletion | 3 | 15.8% | स्कूल में सभी बच्चे बहुत होशियार हैं | सकूल में सभी बच्चे बहुत होषी आर हैं | Inherent vowel dropped — common Hindi pronunciation not reflected in model output |
| substitution | 17 | 89.5% | संगीत मन को शांत करता है | संगीत मन को शान्त करता है | Wrong word substituted — acoustic confusion between similar-sounding Hindi words |

## Detailed Examples Per Category

### deletion
- **Reference**: छोटों को प्यार दो
  **Prediction**: चोटूंको प्यार्दो
  **Cause**: Word dropped — model skips low-energy or fast-spoken syllables


### insertion
- **Reference**: हर दिन एक नया मौका है
  **Prediction**: रव तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर त
  **Cause**: Extra word added — model hallucinates filler words common in Hindi speech


### number_error
- **Reference**: दोस्ती एक अनमोल रिश्ता है
  **Prediction**: दूस्ती एक अन्मोल रिष्टा है
  **Cause**: Number word vs digit form mismatch — Whisper inconsistently transcribes Hindi numerals

- **Reference**: छोटों को प्यार दो
  **Prediction**: चोटूंको प्यार्दो
  **Cause**: Number word vs digit form mismatch — Whisper inconsistently transcribes Hindi numerals

- **Reference**: हर दिन एक नया मौका है
  **Prediction**: रव तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर तर त
  **Cause**: Number word vs digit form mismatch — Whisper inconsistently transcribes Hindi numerals


### proper_noun_risk
- **Reference**: आज का मौसम बहुत सुहावना है
  **Prediction**: आजका मोसम बहुत सुहावना है
  **Cause**: Named entities (persons/places) transcribed phonetically with wrong spelling

- **Reference**: स्कूल में सभी बच्चे बहुत होशियार हैं
  **Prediction**: सकूल में सभी बच्चे बहुत होषी आर हैं
  **Cause**: Named entities (persons/places) transcribed phonetically with wrong spelling

- **Reference**: शिक्षा जीवन का सबसे महत्वपूर्ण हिस्सा है
  **Prediction**: शिक्षा जीवन का सबसे महत्वपून हिस्चा है
  **Cause**: Named entities (persons/places) transcribed phonetically with wrong spelling

- **Reference**: पर्यावरण की सुरक्षा जरूरी है
  **Prediction**: पर्यावरन की सुरक्षा जरूरी है
  **Cause**: Named entities (persons/places) transcribed phonetically with wrong spelling

- **Reference**: बड़ों का सम्मान करो
  **Prediction**: बडूका सम्मान करो
  **Cause**: Named entities (persons/places) transcribed phonetically with wrong spelling


### schwa_deletion
- **Reference**: स्कूल में सभी बच्चे बहुत होशियार हैं
  **Prediction**: सकूल में सभी बच्चे बहुत होषी आर हैं
  **Cause**: Inherent vowel dropped — common Hindi pronunciation not reflected in model output

- **Reference**: शिक्षा जीवन का सबसे महत्वपूर्ण हिस्सा है
  **Prediction**: शिक्षा जीवन का सबसे महत्वपून हिस्चा है
  **Cause**: Inherent vowel dropped — common Hindi pronunciation not reflected in model output

- **Reference**: हर दिन कुछ नया सीखना चाहिए
  **Prediction**: और दिन कुछ नया सीक ना चाहीए.
  **Cause**: Inherent vowel dropped — common Hindi pronunciation not reflected in model output


### substitution
- **Reference**: संगीत मन को शांत करता है
  **Prediction**: संगीत मन को शान्त करता है
  **Cause**: Wrong word substituted — acoustic confusion between similar-sounding Hindi words

- **Reference**: ज्ञान की कोई सीमा नहीं है
  **Prediction**: ग्यान की कोई सीमा नहीं है
  **Cause**: Wrong word substituted — acoustic confusion between similar-sounding Hindi words

- **Reference**: आज का मौसम बहुत सुहावना है
  **Prediction**: आजका मोसम बहुत सुहावना है
  **Cause**: Wrong word substituted — acoustic confusion between similar-sounding Hindi words

- **Reference**: स्कूल में सभी बच्चे बहुत होशियार हैं
  **Prediction**: सकूल में सभी बच्चे बहुत होषी आर हैं
  **Cause**: Wrong word substituted — acoustic confusion between similar-sounding Hindi words

- **Reference**: शिक्षा जीवन का सबसे महत्वपूर्ण हिस्सा है
  **Prediction**: शिक्षा जीवन का सबसे महत्वपून हिस्चा है
  **Cause**: Wrong word substituted — acoustic confusion between similar-sounding Hindi words

