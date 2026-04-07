from flask import Flask, render_template, request, jsonify, session, send_file
import openai
import json
import time
from datetime import datetime
from typing import Dict, List, Optional
import re
from dataclasses import dataclass, asdict
import hashlib
import os
import secrets
from io import BytesIO
import os

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)  # Change this in production

@dataclass
class ChatMessage:
    role: str
    content: str
    timestamp: str
    tokens: Optional[int] = None
    model: Optional[str] = None

@dataclass
class ConversationStats:
    total_messages: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    session_start: str = ""

class ChatbotManager:
    def __init__(self):
        self.client = None
        
    def initialize_client(self, api_key: str, base_url: str = None):
        """Initialize OpenAI client with API key"""
        try:
            self.client = openai.OpenAI(
                api_key=api_key,
                base_url=base_url if base_url else None
            )
            # Test the connection
            self.client.models.list()
            return True
        except Exception as e:
            return False, str(e)
    
    def estimate_tokens(self, text: str) -> int:
        """Rough token estimation (1 token ≈ 4 characters for GPT models)"""
        return len(text) // 4
    
    def calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Calculate approximate cost based on model pricing"""
        pricing = {
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-4-turbo": {"input": 0.01, "output": 0.03},
            "gpt-3.5-turbo": {"input": 0.001, "output": 0.002},
        }
        
        model_key = next((k for k in pricing.keys() if k in model.lower()), "gpt-3.5-turbo")
        rates = pricing[model_key]
        
        return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1000

# Global chatbot manager
chatbot = ChatbotManager()

# Fetch API key from environment variable or hardcoded
API_KEY = os.getenv('OPENAI_API_KEY', 'your-api-key-here')  # Replace with your actual API key or env variable
if not chatbot.initialize_client(API_KEY):
    raise Exception("Failed to initialize OpenAI client with provided API key")

def init_session():
    """Initialize session variables"""
    if 'conversation_history' not in session:
        session['conversation_history'] = []
    if 'stats' not in session:
        session['stats'] = asdict(ConversationStats(
            session_start=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

@app.route('/')
def index():
    init_session()
    return render_template('index.html')

@app.route('/send_message', methods=['POST'])
def send_message():
    data = request.json
    user_message = data.get('message')
    model = data.get('model', 'gpt-4-turbo-preview')  # Default to GPT-4 Turbo
    system_message = data.get('system_message', 'You are a helpful AI assistant. Provide clear, accurate, and helpful responses.')
    
    # Parameters
    temperature = data.get('temperature', 0.7)
    max_tokens = data.get('max_tokens', 1000)
    top_p = data.get('top_p', 1.0)
    frequency_penalty = data.get('frequency_penalty', 0.0)
    presence_penalty = data.get('presence_penalty', 0.0)
    
    try:
        # Add user message to history
        user_msg = ChatMessage(
            role="user",
            content=user_message,
            timestamp=datetime.now().strftime("%H:%M:%S"),
            tokens=chatbot.estimate_tokens(user_message)
        )
        session['conversation_history'].append(asdict(user_msg))
        
        # Prepare messages for API
        messages = []
        if system_message.strip():
            messages.append({"role": "system", "content": system_message})
        
        # Add conversation context (last 10 messages)
        recent_messages = session['conversation_history'][-10:]
        for msg in recent_messages:
            messages.append({"role": msg['role'], "content": msg['content']})
        
        # Generate response
        response = chatbot.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty
        )
        
        assistant_content = response.choices[0].message.content
        
        # Add assistant message to history
        assistant_msg = ChatMessage(
            role="assistant",
            content=assistant_content,
            timestamp=datetime.now().strftime("%H:%M:%S"),
            tokens=chatbot.estimate_tokens(assistant_content),
            model=model
        )
        session['conversation_history'].append(asdict(assistant_msg))
        
        # Update stats
        stats = session['stats']
        stats['total_messages'] += 2  # user + assistant
        stats['total_tokens'] += (user_msg.tokens or 0) + (assistant_msg.tokens or 0)
        
        # Calculate cost
        input_tokens = sum(chatbot.estimate_tokens(msg["content"]) for msg in messages)
        output_tokens = chatbot.estimate_tokens(assistant_content)
        cost = chatbot.calculate_cost(model, input_tokens, output_tokens)
        stats['total_cost'] += cost
        
        session['stats'] = stats
        session.modified = True
        
        return jsonify({
            'success': True,
            'response': assistant_content,
            'stats': stats
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/clear_conversation', methods=['POST'])
def clear_conversation():
    session['conversation_history'] = []
    session['stats'] = asdict(ConversationStats(
        session_start=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))
    session.modified = True
    return jsonify({'success': True})

@app.route('/export_conversation')
def export_conversation():
    export_data = {
        "conversation": session.get('conversation_history', []),
        "stats": session.get('stats', {}),
        "exported_at": datetime.now().isoformat()
    }
    
    # Create file in memory
    file_content = json.dumps(export_data, indent=2)
    file_buffer = BytesIO(file_content.encode())
    
    filename = f"chat_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    
    return send_file(
        file_buffer,
        as_attachment=True,
        download_name=filename,
        mimetype='application/json'
    )

@app.route('/get_conversation')
def get_conversation():
    return jsonify({
        'conversation': session.get('conversation_history', []),
        'stats': session.get('stats', {}),
        'api_configured': True  # Always true since API is initialized server-side
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)