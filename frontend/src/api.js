
import axios from "axios";

const API = axios.create({
    baseURL: "http://127.0.0.1:8000",
});

export const uploadPDF = async (file) => {
    const formData = new FormData();
    formData.append("file", file);

    const response = await API.post("/upload", formData);

    return response.data;
};

export const sendMessage = async (documentId, question) => {
    const response = await API.post("/chat", {
        document_id: documentId,
        question: question,
    });

    return response.data;
};
