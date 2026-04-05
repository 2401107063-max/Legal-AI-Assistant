# AI-Powered Legal Assistance System using RAG

## Overview
This project is an AI-powered legal assistance system designed to help users understand legal procedures, ask legal questions, and receive guidance for filing complaints or cases.

The system uses Retrieval-Augmented Generation (RAG) to ensure responses are grounded in relevant legal information rather than generic language model outputs.

## Problem Statement
Accessing correct legal information is often difficult due to complex procedures and lack of awareness. This project aims to simplify legal guidance by providing an AI assistant that asks structured, legally relevant questions and guides users toward appropriate legal actions.

## System Architecture
1. User submits a legal query
2. Relevant legal documents are retrieved using vector similarity search
3. Retrieved context is injected into the prompt
4. Local LLM generates a grounded legal response
5. Follow-up questions collect missing legal details

## Tech Stack
- Backend: FastAPI
- LLM Runtime: Ollama (Local LLM)
- AI Technique: Retrieval-Augmented Generation (RAG)
- Database: Vector Database
- Language: Python

## Features
- Legal question answering with contextual grounding
- Vector-based legal document retrieval
- Privacy-friendly local LLM inference
- Dynamic follow-up questioning for legal clarity
- Session-based memory for form guidance

## Setup Instructions
1. Start Ollama
   ollama serve

2. Run Backend
   uvicorn main:app --reload

3. Access API
   http://localhost:8000

## Future Scope
- Integration with official legal filing portals
- Multilingual legal assistance
- Frontend interface for public use
- Legal document summarization

## Author
Nithin G M
GitHub: https://github.com/nithingm22
LinkedIn: https://linkedin.com/in/nithin-g-m-146699352/
