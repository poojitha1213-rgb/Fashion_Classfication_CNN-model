
import React, { useState } from "react";
import axios from "axios";

function App() {

  const [file, setFile] = useState(null);

  const [preview, setPreview] = useState(null);

  const [result, setResult] = useState("");

  const [confidence, setConfidence] = useState("");

  // Handle File Change
  const handleFileChange = (event) => {

    const selectedFile = event.target.files[0];

    setFile(selectedFile);

    // Create Image Preview
    setPreview(
      URL.createObjectURL(selectedFile)
    );
  };

  // Predict Function
  const handlePredict = async () => {

    if (!file) {

      alert("Please upload image");

      return;
    }

    const formData = new FormData();

    formData.append("file", file);

    try {

      const response = await axios.post(
        "http://localhost:5000/predict",
        formData
      );

      setResult(response.data.category);

      setConfidence(
        (response.data.confidence * 100).toFixed(2)
      );

    } catch (error) {

      console.log(error);

      alert("Backend connection failed");
    }
  };

  return (

    <div
      style={{
        textAlign: "center",
        marginTop: "40px",
        fontFamily: "Arial"
      }}
    >

      <h1>Fashion Classification App</h1>

      <input
        type="file"
        onChange={handleFileChange}
      />

      <br /><br />

      {/* Image Preview */}
      {
        preview && (

          <img
            src={preview}
            alt="Preview"
            width="250"
            height="250"
            style={{
              objectFit: "cover",
              borderRadius: "10px",
              border: "2px solid gray"
            }}
          />
        )
      }

      <br /><br />

      <button onClick={handlePredict}>
        Predict
      </button>

      <br /><br />

      <h2>
        Category: {result}
      </h2>

      <h3>
        Confidence: {confidence}%
      </h3>

    </div>
  );
}

export default App;

