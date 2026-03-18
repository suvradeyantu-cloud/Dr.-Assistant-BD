import { GoogleGenAI, Type, Modality, ThinkingLevel } from "@google/genai";

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY || "" });

export interface MedicineSuggestion {
  genericName: string;
  brandNames: string[];
  form: string; // e.g., Capsule, Tablet, Syrup, Sachet, Injection, Infusion, Inhalation
  dosage: string;
  duration: string;
  indication: string;
  contraindications?: string;
  sideEffects?: string;
  clinicalReasoning?: string;
  pediatricDose?: {
    isPediatric: boolean;
    targetWeight?: string;
    dosePerKg?: string;
    calculation?: string;
    finalDose?: string;
  };
}

export interface ClinicalSuggestion {
  impression?: string;
  differentialDiagnoses: string[];
  medicines: MedicineSuggestion[];
  investigations: string[];
  advice: string[];
  redFlags?: string[];
  followUp?: string;
}

// 1. Clinical Suggestions with Search Grounding (Grounded in Medex)
export async function getClinicalSuggestions(
  complaint: string, 
  age?: string, 
  gender?: string,
  weight?: string,
  image?: { data: string; mimeType: string },
  vitals?: { bp?: string; pulse?: string; temp?: string; o2?: string },
  lang: 'en' | 'bn' = 'en'
): Promise<ClinicalSuggestion> {
  // Use Pro for image understanding or complex analysis, Flash for text-only
  const model = image ? "gemini-3.1-pro-preview" : "gemini-3-flash-preview";
  
  const patientContext = `Patient: ${age ? age + ' years old' : 'Age unknown'}, ${gender || 'Gender unknown'}${weight ? ', Weight: ' + weight + ' kg' : ''}.
  Vitals: ${vitals?.bp ? 'BP: ' + vitals.bp : 'BP unknown'}, ${vitals?.pulse ? 'Pulse: ' + vitals.pulse : 'Pulse unknown'}, ${vitals?.temp ? 'Temp: ' + vitals.temp : 'Temp unknown'}, ${vitals?.o2 ? 'O2 Sat: ' + vitals.o2 : 'O2 unknown'}.`;
  
  const prompt = `You are a highly accurate medical assistant for doctors in Bangladesh. 
  Reference data: medex.com.bd and standard clinical guidelines (WHO, NICE, DGHS Bangladesh).
  ${patientContext}
  Based on the following chief complaint/indication: "${complaint}", provide clinical suggestions.
  
  LANGUAGE REQUIREMENT: 
  - If lang is 'bn', provide all text fields (impression, dosage, duration, clinicalReasoning, advice, redFlags, followUp, etc.) in BANGLA.
  - Generic names and brand names should remain in English (or English with Bangla in brackets).
  - Current language setting: ${lang === 'bn' ? 'BANGLA' : 'ENGLISH'}.
  
  IF AN IMAGE IS PROVIDED:
  - Analyze the image (it could be a handwritten prescription, a lab report, or a clinical photo of a condition).
  - Extract relevant findings and incorporate them into your analysis.
  
  Provide:
  1. Impression: A concise summary of the disease or condition identified from the image, text, and vitals.
  2. Top 3 differential diagnoses.
  3. Medicine suggestions:
     - PRIORITIZE medicines that are most commonly prescribed and widely available in Bangladesh for this condition.
     - Use common drug brand names in Bangladesh (e.g., Square, Incepta, Beximco brands).
     - Show the generic name in brackets next to the brand name (e.g., "Napa (Paracetamol)").
     - Include the available form: Capsule, Tablet, Syrup (Syp), Sachet, Injection, Infusion, or Inhalation.
     - Provide standard dosage for this specific patient age/gender/weight/vitals, and duration.
     - Add "clinicalReasoning": A brief explanation of why this medicine is appropriate for this specific patient.
  4. Necessary investigations (Lab tests, Imaging, etc.).
  5. General advice for the patient.
  6. Red Flags: List 2-3 dangerous symptoms the patient should watch out for that require immediate ER visit.
  7. Follow-up: Suggest when the patient should return for review.
  
  FOR EACH MEDICINE:
  - Provide common contraindications and common side effects based on medex.com.bd data.
  
  CRITICAL FOR PEDIATRIC PATIENTS (Age < 18):
  - If weight is provided (${weight || 'not provided'}), you MUST calculate the exact pediatric dose using standard mg/kg/day or mg/kg/dose formulas.
  - Clearly state the calculation logic.
  - Use common Bangladeshi pediatric formulations.
  - Fill the "pediatricDose" object with:
    - isPediatric: true
    - targetWeight: the weight used for calculation (e.g., "12 kg")
    - dosePerKg: the unit dose (e.g., "15 mg/kg")
    - calculation: the math (e.g., "15mg * 12kg = 180mg")
    - finalDose: the volume or amount (e.g., "7.5 ml" or "180 mg")
  - The main "dosage" field should still contain the human-readable instruction.
  
  Focus on the Bangladeshi clinical context and availability of drugs. Ensure high medical accuracy.`;

  const parts: any[] = [{ text: prompt }];
  if (image) {
    parts.push({
      inlineData: {
        data: image.data,
        mimeType: image.mimeType
      }
    });
  }

  const response = await ai.models.generateContent({
    model,
    contents: [{ parts }],
    config: {
      tools: [{ googleSearch: {} }],
      responseMimeType: "application/json",
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          impression: { type: Type.STRING },
          differentialDiagnoses: { type: Type.ARRAY, items: { type: Type.STRING } },
          medicines: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                genericName: { type: Type.STRING },
                brandNames: { type: Type.ARRAY, items: { type: Type.STRING } },
                form: { type: Type.STRING },
                dosage: { type: Type.STRING },
                duration: { type: Type.STRING },
                indication: { type: Type.STRING },
                contraindications: { type: Type.STRING },
                sideEffects: { type: Type.STRING },
                clinicalReasoning: { type: Type.STRING },
                pediatricDose: {
                  type: Type.OBJECT,
                  properties: {
                    isPediatric: { type: Type.BOOLEAN },
                    targetWeight: { type: Type.STRING },
                    dosePerKg: { type: Type.STRING },
                    calculation: { type: Type.STRING },
                    finalDose: { type: Type.STRING }
                  }
                }
              },
              required: ["genericName", "brandNames", "form", "dosage", "duration", "contraindications", "sideEffects", "clinicalReasoning"]
            }
          },
          investigations: { type: Type.ARRAY, items: { type: Type.STRING } },
          advice: { type: Type.ARRAY, items: { type: Type.STRING } },
          redFlags: { type: Type.ARRAY, items: { type: Type.STRING } },
          followUp: { type: Type.STRING }
        },
        required: ["impression", "differentialDiagnoses", "medicines", "investigations", "advice", "redFlags", "followUp"]
      }
    }
  });

  return JSON.parse(response.text || "{}") as ClinicalSuggestion;
}

// 2. AI Powered Chatbot with Thinking Mode (Pro)
export async function chatWithGemini(message: string, history: any[] = [], lang: 'en' | 'bn' = 'en') {
  const model = "gemini-3.1-pro-preview";
  const chat = ai.chats.create({
    model,
    config: {
      systemInstruction: `You are a highly intelligent clinical assistant for doctors in Bangladesh. Use your thinking mode to handle complex medical queries. Provide accurate, evidence-based information.
      LANGUAGE: Respond in ${lang === 'bn' ? 'BANGLA' : 'ENGLISH'}.`,
      thinkingConfig: { thinkingLevel: ThinkingLevel.HIGH }
    }
  });

  const response = await chat.sendMessage({ message });
  return response.text;
}

// 3. Fast AI Responses (Flash Lite)
export async function getQuickResponse(prompt: string, lang: 'en' | 'bn' = 'en') {
  const model = "gemini-3.1-flash-lite-preview";
  const response = await ai.models.generateContent({
    model,
    contents: [{ parts: [{ text: prompt }] }],
    config: {
      systemInstruction: `Provide a very fast, concise response to the user's query. Respond in ${lang === 'bn' ? 'BANGLA' : 'ENGLISH'}.`
    }
  });
  return response.text;
}

// 4. Generate Speech (TTS)
export async function generateSpeech(text: string) {
  const model = "gemini-2.5-flash-preview-tts";
  const response = await ai.models.generateContent({
    model,
    contents: [{ parts: [{ text }] }],
    config: {
      responseModalities: [Modality.AUDIO],
      speechConfig: {
        voiceConfig: {
          prebuiltVoiceConfig: { voiceName: 'Kore' }
        }
      }
    }
  });

  const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
  if (base64Audio) {
    return `data:audio/mpeg;base64,${base64Audio}`;
  }
  return null;
}

// 5. Maps Grounding (Nearby Facilities)
export async function findNearbyFacilities(query: string, lat?: number, lng?: number, lang: 'en' | 'bn' = 'en') {
  const model = "gemini-2.5-flash";
  const response = await ai.models.generateContent({
    model,
    contents: [{ parts: [{ text: `${query}. Provide the response in ${lang === 'bn' ? 'BANGLA' : 'ENGLISH'}.` }] }],
    config: {
      tools: [{ googleMaps: {} }],
      toolConfig: {
        retrievalConfig: {
          latLng: lat && lng ? { latitude: lat, longitude: lng } : undefined
        }
      }
    }
  });

  return {
    text: response.text,
    places: response.candidates?.[0]?.groundingMetadata?.groundingChunks
  };
}

// 6. Quick Drug Search (Search Grounding)
export async function searchDrugInfo(query: string, lang: 'en' | 'bn' = 'en') {
  const model = "gemini-3-flash-preview";
  const response = await ai.models.generateContent({
    model,
    contents: [{ parts: [{ text: `Provide comprehensive information about the drug: ${query}. 
    1. List major Bangladeshi brand names (e.g., from Square, Incepta, Beximco).
    2. Detail common formulations and strengths available in Bangladesh (e.g., Tablet 500mg, Syrup 120mg/5ml).
    3. Include critical drug interaction warnings and safety precautions.
    4. Reference medex.com.bd for accuracy.
    LANGUAGE: Provide the summary in ${lang === 'bn' ? 'BANGLA' : 'ENGLISH'}. Brand names can be in English.` }] }],
    config: {
      tools: [{ googleSearch: {} }]
    }
  });

  return response.text;
}

export interface RefinedQuery {
  primary: string;
  related: string[];
}

// 7. Expand Disease Query (Fuzzy Matching & Related Conditions)
export async function expandDiseaseQuery(query: string): Promise<RefinedQuery> {
  const model = "gemini-3.1-flash-lite-preview";
  const response = await ai.models.generateContent({
    model,
    contents: [{ parts: [{ text: `The user searched for a disease: "${query}". 
    1. Correct any spelling mistakes (fuzzy matching).
    2. If it's a broad term, suggest more specific or related clinical conditions common in Bangladesh.
    3. Return a JSON object with:
       - "primary": the most accurate clinical term for the query.
       - "related": an array of 2-3 related or more specific conditions.
    Example: "typhod" -> { "primary": "Typhoid Fever", "related": ["Paratyphoid Fever", "Enteric Fever"] }
    Example: "fever" -> { "primary": "Fever of Unknown Origin", "related": ["Dengue Fever", "Typhoid Fever", "Malaria"] }` }] }],
    config: {
      responseMimeType: "application/json",
      systemInstruction: "You are a clinical query refiner. Return ONLY the requested JSON."
    }
  });
  
  try {
    return JSON.parse(response.text || "{}") as RefinedQuery;
  } catch (e) {
    return { primary: query, related: [] };
  }
}
