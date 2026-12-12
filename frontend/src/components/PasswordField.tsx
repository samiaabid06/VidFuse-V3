import { useState } from 'react';
import { FormField, type FormFieldProps } from './FormField';

export function PasswordField(props: Omit<FormFieldProps, 'type' | 'trailing'>) {
  const [visible, setVisible] = useState(false);

  return (
    <FormField
      {...props}
      type={visible ? 'text' : 'password'}
      spellCheck={false}
      autoCapitalize="none"
      trailing={
        <button
          type="button"
          className="reveal"
          onClick={() => setVisible((value) => !value)}
          aria-label={`${visible ? 'Hide' : 'Show'} ${props.label.toLowerCase()}`}
        >
          {visible ? 'Hide' : 'Show'}
        </button>
      }
    />
  );
}
