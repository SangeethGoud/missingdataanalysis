function bindPasswordToggles() {
  document.querySelectorAll(".toggle-password").forEach((button) => {
    button.addEventListener("click", () => {
      const targetId = button.getAttribute("data-target");
      const input = document.getElementById(targetId);
      if (!input) {
        return;
      }

      const makeVisible = input.type === "password";
      input.type = makeVisible ? "text" : "password";
      button.textContent = makeVisible ? "Hide" : "Show";
    });
  });
}

function bindFormState(formId, submitId) {
  const form = document.getElementById(formId);
  const submit = document.getElementById(submitId);
  if (!form || !submit) {
    return;
  }

  const requiredFields = Array.from(form.querySelectorAll("input[required]"));

  const syncState = () => {
    const isValid = requiredFields.every((input) => input.value.trim().length > 0);
    submit.disabled = !isValid;
  };

  requiredFields.forEach((input) => {
    input.addEventListener("input", syncState);
  });

  form.addEventListener("submit", () => {
    submit.disabled = true;
    const originalText = submit.textContent;
    submit.dataset.originalText = originalText;
    submit.textContent = "Please wait...";
  });

  syncState();
}

bindPasswordToggles();
bindFormState("loginForm", "loginSubmit");
bindFormState("signupForm", "signupSubmit");
