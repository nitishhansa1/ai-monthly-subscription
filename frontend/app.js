document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('analyzer-form');
    const submitBtn = document.getElementById('submit-btn');
    const spinner = document.getElementById('spinner');
    const btnText = submitBtn.querySelector('span');
    const resultsContainer = document.getElementById('results');
    const predictedCostEl = document.getElementById('predicted-cost');
    const recommendationsList = document.getElementById('recommendations-list');
    const errorMessage = document.getElementById('error-message');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        // UI Reset
        errorMessage.classList.add('hidden');
        resultsContainer.classList.add('hidden');
        resultsContainer.style.position = 'absolute';
        
        // Loading State
        btnText.style.display = 'none';
        spinner.style.display = 'block';
        submitBtn.disabled = true;

        // Gather Data
        const requestData = {
            Subscription_Type: parseInt(document.getElementById('subscription-type').value),
            Plan_Type: parseInt(document.getElementById('plan-type').value),
            Usage_Hours_Per_Month: parseInt(document.getElementById('usage-hours').value),
            Monthly_Fee: parseFloat(document.getElementById('monthly-fee').value),
            Auto_Renew: parseInt(document.getElementById('auto-renew').value),
            User_Income: parseInt(document.getElementById('user-income').value),
            age: parseInt(document.getElementById('age').value),
            gender: parseInt(document.getElementById('gender').value)
        };

        try {
            // Call FastAPI backend (assume running on localhost:8000)
            const response = await fetch('http://127.0.0.1:8000/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(requestData)
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.detail || 'Failed to fetch predictions');
            }

            const data = await response.json();

            // Populate Data
            predictedCostEl.textContent = data.predicted_monthly_cost.toFixed(2);
            
            recommendationsList.innerHTML = '';
            data.recommendations.forEach(rec => {
                const li = document.createElement('li');
                li.textContent = rec;
                recommendationsList.appendChild(li);
            });

            // Show Results
            resultsContainer.style.position = 'relative';
            resultsContainer.classList.remove('hidden');

            // Scroll to results smoothly
            resultsContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });

        } catch (error) {
            errorMessage.textContent = error.message;
            errorMessage.classList.remove('hidden');
        } finally {
            // Reset Button State
            btnText.style.display = 'inline';
            spinner.style.display = 'none';
            submitBtn.disabled = false;
        }
    });
});
