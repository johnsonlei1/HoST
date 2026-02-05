import json
import os
import google.generativeai as genai
from typing import List, Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class DeviceRecommender:
    def __init__(self, devices_file: str = "devices.json", api_key: str = None):
        """
        Initialize the Device Recommender
        
        Args:
            devices_file: Path to JSON file containing device data
            api_key: Gemini API key (can also be set as environment variable GEMINI_API_KEY)
        """
        self.devices_file = devices_file
        self.devices = self.load_devices()
        
        # Configure Gemini API
        if api_key:
            genai.configure(api_key=api_key)
        else:
            # Try to get API key from environment variable
            api_key = os.getenv('GEMINI_API_KEY')
            if not api_key:
                raise ValueError("Gemini API key must be provided either as parameter or GEMINI_API_KEY environment variable")
            genai.configure(api_key=api_key)
        
        # Initialize the model
        self.model = genai.GenerativeModel('gemini-3-flash-preview')
    
    def load_devices(self) -> List[Dict[str, Any]]:
        """Load devices from JSON file"""
        try:
            with open(self.devices_file, 'r') as file:
                data = json.load(file)
                return data.get('devices', [])
        except FileNotFoundError:
            print(f"Error: {self.devices_file} not found.")
            return []
        except json.JSONDecodeError:
            print(f"Error: Invalid JSON in {self.devices_file}")
            return []
    
    def create_prompt(self, user_input: str) -> str:
        """Create a prompt for Gemini including device data and user requirements"""
        devices_text = json.dumps(self.devices, indent=2)
        
        prompt = f"""
You are a device recommender system. Based on the user's requirements, recommend the most suitable device from the available options.

Available Devices:
{devices_text}

Device Scoring System (1-5 scale):
- Affordability: 1 = Very Expensive, 5 = Very Affordable
- Cognitive Score: 1 = Requires High Cognitive Ability, 5 = Easy to Use (Low Cognitive Requirements)
- Physical Score: 1 = Requires High Physical Ability, 5 = Easy to Use Physically
- Battery Life: 1 = Short Battery Life, 5 = Long Battery Life

Device Types:
- fall_detection: Devices that detect falls and alert caregivers
- medication_dispenser: Devices that help manage and dispense medications
- voice_smart_home: Voice-controlled smart home devices

User Requirements: {user_input}

Please analyze the user's needs and recommend the most suitable device. Provide your response in the following JSON format:
{{
    "recommended_device": "device_name",
    "reasoning": "explanation of why this device was chosen based on the user's requirements",
    "match_score": "score from 1-10 indicating how well this device matches the requirements"
}}

Only respond with the JSON, no additional text.
        """
        
        return prompt
    
    def get_recommendation(self, user_input: str) -> Dict[str, Any]:
        """Get device recommendation from Gemini based on user input"""
        try:
            prompt = self.create_prompt(user_input)
            response = self.model.generate_content(prompt)
            
            # Parse the JSON response
            response_text = response.text.strip()
            # Remove any markdown formatting if present
            if response_text.startswith('```json'):
                response_text = response_text[7:-3]
            elif response_text.startswith('```'):
                response_text = response_text[3:-3]
            
            recommendation = json.loads(response_text)
            return recommendation
            
        except json.JSONDecodeError:
            return {
                "recommended_device": "Error",
                "reasoning": "Failed to parse AI response",
                "match_score": "0"
            }
        except Exception as e:
            return {
                "recommended_device": "Error",
                "reasoning": f"An error occurred: {str(e)}",
                "match_score": "0"
            }
    
    def get_device_details(self, device_name: str) -> Dict[str, Any]:
        """Get full details of a specific device"""
        for device in self.devices:
            if device['name'].lower() == device_name.lower():
                return device
        return None
    
    def display_recommendation(self, recommendation: Dict[str, Any]):
        """Display the recommendation in a formatted way"""
        print("\n" + "="*50)
        print("DEVICE RECOMMENDATION")
        print("="*50)
        
        device_name = recommendation.get('recommended_device', 'Unknown')
        reasoning = recommendation.get('reasoning', 'No reasoning provided')
        match_score = recommendation.get('match_score', 'Unknown')
        
        print(f"Recommended Device: {device_name}")
        print(f"Match Score: {match_score}/10")
        print(f"\nReasoning: {reasoning}")
        
        # Show device details if available
        device_details = self.get_device_details(device_name)
        if device_details:
            print(f"\nDevice Details:")
            print(f"  Type: {device_details['type']}")
            print(f"  Affordability: {device_details['affordability']}/5")
            print(f"  Cognitive Score: {device_details['cognitive_score']}/5")
            print(f"  Physical Score: {device_details['physical_score']}/5")
            print(f"  Battery Life: {device_details['battery_life']}/5")
        
        print("="*50)
    
    def run(self):
        """Main application loop"""
        print("Welcome to the Device Recommender!")
        print("This system will help you find the best device based on your needs.")
        print("Type 'quit' or 'exit' to stop the program.\n")
        
        while True:
            try:
                user_input = input("Please describe your device requirements: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("Thank you for using the Device Recommender!")
                    break
                
                if not user_input:
                    print("Please enter your requirements.")
                    continue
                
                print("Analyzing your requirements...")
                recommendation = self.get_recommendation(user_input)
                self.display_recommendation(recommendation)
                
                print("\n")
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"An error occurred: {e}")

def main():
    """Main function to run the application"""
    try:
        recommender = DeviceRecommender()
        recommender.run()
    except Exception as e:
        print(f"Failed to initialize Device Recommender: {e}")
        print("\nPlease make sure you have:")
        print("1. Set your Gemini API key as GEMINI_API_KEY environment variable, or")
        print("2. Pass it directly to DeviceRecommender(api_key='your_key')")
        print("3. Installed the required package: pip install google-generativeai")

if __name__ == "__main__":
    main()